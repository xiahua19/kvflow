#include "kvflow/tier_ssd.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include "kvflow/tier_util.h"

#ifdef KVFLOW_WITH_CUFILE
#include <cufile.h>
#endif

namespace kvflow {
namespace {

constexpr uint32_t kMagic = 0x4b564653u;  // "KVFS"
constexpr uint32_t kVersion = 1;
constexpr uint32_t kStateLive = 1;

// Everything in the first 4096 bytes of a record. The header CRC covers the
// fields before it, so a torn or foreign block is rejected before its payload
// is ever copied out.
struct RecordHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t key_lo;
  uint64_t key_hi;
  uint64_t parent_lo;
  uint64_t parent_hi;
  uint64_t tick;
  uint64_t payload_bytes;
  uint32_t payload_crc;
  uint32_t header_crc;
  uint32_t state;
  uint32_t reserved;
};
static_assert(sizeof(RecordHeader) <= kSsdHeaderBytes, "record header must fit one block");

uint32_t HeaderCrc(const RecordHeader& h) {
  return Crc32c(&h, offsetof(RecordHeader, header_crc));
}

bool MkdirP(const std::string& path) {
  if (path.empty()) return false;
  std::string cur;
  size_t i = 0;
  while (i <= path.size()) {
    size_t next = path.find('/', i);
    if (next == std::string::npos) next = path.size();
    cur = path.substr(0, next);
    if (!cur.empty() && mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    i = next + 1;
  }
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

class SsdTierImpl final : public SsdTier {
 public:
  SsdTierImpl(const SsdTierOptions& opt, std::vector<int> fds, bool o_direct)
      : opt_(opt),
        fds_(std::move(fds)),
        o_direct_(o_direct),
        record_bytes_(kSsdHeaderBytes + AlignUp(opt.page_bytes, kSsdHeaderBytes)),
        bitmap_(opt.slots) {
    for (uint32_t i = 0; i < opt.bounce_buffers; ++i) {
      uint8_t* b = static_cast<uint8_t*>(AlignedAlloc(kSsdHeaderBytes, record_bytes_));
      bounce_all_.push_back(b);
      bounce_free_.push_back(b);
    }
  }

  ~SsdTierImpl() override {
    for (uint8_t* b : bounce_all_) AlignedFree(b);
    for (int fd : fds_) {
      if (fd >= 0) close(fd);
    }
  }

  TierKind kind() const override { return TierKind::Ssd; }
  uint32_t slot_bytes() const override { return opt_.page_bytes; }
  uint64_t capacity_bytes() const override {
    return static_cast<uint64_t>(opt_.slots) * record_bytes_;
  }
  uint32_t slot_count() const override { return opt_.slots; }
  uint32_t slots_used() const override { return bitmap_.used(); }
  bool o_direct() const override { return o_direct_; }
  uint32_t segments() const override { return static_cast<uint32_t>(fds_.size()); }

  uint64_t Acquire() override {
    uint32_t slot = bitmap_.Acquire();
    return slot == 0xFFFFFFFFu ? kInvalidLoc : slot;
  }

  void Release(uint64_t loc) override {
    if (loc == kInvalidLoc) return;
    // The record header is deliberately left in place: its bytes are still a
    // valid page, so a crash that resurrects it after a restart is harmless
    // (the directory is rebuilt from the same headers either way), whereas
    // rewriting it here could race with a reuse of the same slot.
    bitmap_.Release(static_cast<uint32_t>(loc));
  }

  void* Map(uint64_t) override { return nullptr; }

  Status Read(uint64_t loc, void* dst, size_t n) override {
    if (loc >= opt_.slots) return Status::Invalid("ssd slot out of range");
    if (n > opt_.page_bytes) return Status::Invalid("read larger than a page");
    uint8_t* buf = GetBounce();
    Status st = PreadFull(FdFor(loc), buf, record_bytes_, OffsetOf(loc));
    if (st.ok()) st = ValidateAndCopy(buf, dst, n);
    PutBounce(buf);
    return st;
  }

  Status Write(uint64_t loc, const void* src, size_t n) override {
    PageMeta meta;
    return WritePage(loc, meta, src, n);
  }

  Status WritePage(uint64_t loc, const PageMeta& meta, const void* src, size_t n) override {
    if (loc >= opt_.slots) return Status::Invalid("ssd slot out of range");
    if (n > opt_.page_bytes) return Status::Invalid("write larger than a page");
    uint8_t* buf = GetBounce();
    FillRecord(buf, meta, src, n);
    Status st = PwriteFull(FdFor(loc), buf, record_bytes_, OffsetOf(loc));
    PutBounce(buf);
    return st;
  }

  void SubmitRead(uint64_t loc, void* dst, size_t n, Target target, IoDone done) override {
    SubmitOneRead(loc, dst, n, target, done);
  }

  void SubmitReadBatch(const uint64_t* locs, void* const* dsts, const IoDone* dones, size_t count,
                       Target target) override {
    if (count == 0) return;
    std::vector<IoOp> ops(count);
    std::vector<Op*> ctxs(count);
    for (size_t i = 0; i < count; ++i) {
      ctxs[i] = BuildReadOp(locs[i], dsts[i], slot_bytes(), target, dones[i], &ops[i]);
    }
    if (opt_.io == nullptr) {
      for (size_t i = 0; i < count; ++i) RunInline(ctxs[i]);
      return;
    }
    // One kernel entry for the whole restore.
    opt_.io->SubmitBatch(ops.data(), count);
  }

  void SubmitWrite(uint64_t loc, const void* src, size_t n, IoDone done) override {
    PageMeta meta;
    SubmitWritePage(loc, meta, src, n, done);
  }

  void SubmitWritePage(uint64_t loc, const PageMeta& meta, const void* src, size_t n,
                       IoDone done) override {
    if (loc >= opt_.slots || n > opt_.page_bytes) {
      if (done.fn != nullptr) done.fn(done.ctx, EINVAL);
      return;
    }
    Op* op = new Op{this, loc, nullptr, n, done, GetBounce(), 0};
    // The record is assembled here, so the caller's buffer is free as soon as
    // this returns even though the device write has not started yet.
    FillRecord(op->buf, meta, src, n);
    if (opt_.io == nullptr) {
      RunInline(op);
      return;
    }
    IoOp iop;
    iop.kind = IoOp::kWrite;
    iop.fd = FdFor(loc);
    iop.buf = op->buf;
    iop.offset = OffsetOf(loc);
    iop.len = record_bytes_;
    iop.tier = static_cast<uint32_t>(TierKind::Ssd);
    iop.done = IoDone{&SsdTierImpl::OnIoDone, op};
    opt_.io->Submit(iop);
  }

  void Drain() override {
    if (opt_.io != nullptr) opt_.io->Drain();
  }

  Status Scan(std::vector<SsdRecord>* out) override {
    out->clear();
    uint8_t* buf = GetBounce();
    Status st = Status::OK();
    for (uint32_t loc = 0; loc < opt_.slots; ++loc) {
      ssize_t rc = pread(FdFor(loc), buf, kSsdHeaderBytes, static_cast<off_t>(OffsetOf(loc)));
      if (rc < 0) {
        if (errno == EINTR) {
          --loc;
          continue;
        }
        st = Status::Io(std::string("ssd scan: ") + strerror(errno));
        break;
      }
      if (rc < static_cast<ssize_t>(kSsdHeaderBytes)) continue;  // never written
      RecordHeader h;
      std::memcpy(&h, buf, sizeof(h));
      if (h.magic != kMagic || h.version != kVersion || h.state != kStateLive) continue;
      if (HeaderCrc(h) != h.header_crc) continue;
      if (h.payload_bytes != opt_.page_bytes) continue;
      SsdRecord rec;
      rec.key.lo = h.key_lo;
      rec.key.hi = h.key_hi;
      rec.parent.lo = h.parent_lo;
      rec.parent.hi = h.parent_hi;
      rec.tick = h.tick;
      rec.loc = loc;
      rec.payload_bytes = h.payload_bytes;
      out->push_back(rec);
      bitmap_.Occupy(loc);
    }
    PutBounce(buf);
    return st;
  }

  std::string Describe() const override {
    std::string s = "ssd segments=" + std::to_string(fds_.size());
    s += o_direct_ ? " o_direct" : " buffered";
    s += opt_.io != nullptr ? std::string(" io=") + opt_.io->name() : " io=inline";
    s += GdsAvailable() ? " gds=available" : " gds=off";
    return s;
  }

  const std::vector<uint8_t*>& initial_bounce() const { return bounce_all_; }
  const std::vector<int>& fds() const { return fds_; }

 private:
  struct Op {
    SsdTierImpl* self;
    uint64_t loc;
    void* dst;
    size_t n;
    IoDone done;
    uint8_t* buf;
    int status;
  };

  static uint32_t AlignUp(uint32_t v, uint32_t a) { return (v + a - 1) / a * a; }

  int FdFor(uint64_t loc) const {
    size_t seg = static_cast<size_t>(loc / opt_.slots_per_segment);
    return seg < fds_.size() ? fds_[seg] : -1;
  }

  uint64_t OffsetOf(uint64_t loc) const {
    return (loc % opt_.slots_per_segment) * record_bytes_;
  }

  uint8_t* GetBounce() {
    {
      std::lock_guard<std::mutex> lock(bounce_mu_);
      if (!bounce_free_.empty()) {
        uint8_t* b = bounce_free_.back();
        bounce_free_.pop_back();
        return b;
      }
    }
    uint8_t* b = static_cast<uint8_t*>(AlignedAlloc(kSsdHeaderBytes, record_bytes_));
    std::lock_guard<std::mutex> lock(bounce_mu_);
    bounce_all_.push_back(b);
    return b;
  }

  void PutBounce(uint8_t* buf) {
    std::lock_guard<std::mutex> lock(bounce_mu_);
    bounce_free_.push_back(buf);
  }

  void FillRecord(uint8_t* buf, const PageMeta& meta, const void* src, size_t n) {
    std::memset(buf, 0, kSsdHeaderBytes);
    RecordHeader h;
    h.magic = kMagic;
    h.version = kVersion;
    h.key_lo = meta.key.lo;
    h.key_hi = meta.key.hi;
    h.parent_lo = meta.parent.lo;
    h.parent_hi = meta.parent.hi;
    h.tick = meta.tick;
    h.payload_bytes = n;
    h.payload_crc = Crc32c(src, n);
    h.header_crc = 0;
    h.state = kStateLive;
    h.reserved = 0;
    h.header_crc = HeaderCrc(h);
    std::memcpy(buf, &h, sizeof(h));
    std::memcpy(buf + kSsdHeaderBytes, src, n);
    size_t pad = record_bytes_ - kSsdHeaderBytes - n;
    if (pad > 0) std::memset(buf + kSsdHeaderBytes + n, 0, pad);
  }

  Status ValidateAndCopy(const uint8_t* buf, void* dst, size_t n) {
    RecordHeader h;
    std::memcpy(&h, buf, sizeof(h));
    if (h.magic != kMagic || h.version != kVersion || h.state != kStateLive) {
      return Status::Io("ssd record header is not valid");
    }
    if (HeaderCrc(h) != h.header_crc) return Status::Checksum("ssd record header crc mismatch");
    if (h.payload_bytes < n) return Status::Io("ssd record is shorter than the request");
    const uint8_t* payload = buf + kSsdHeaderBytes;
    if (Crc32c(payload, static_cast<size_t>(h.payload_bytes)) != h.payload_crc) {
      return Status::Checksum("ssd payload crc mismatch");
    }
    std::memcpy(dst, payload, n);
    return Status::OK();
  }

  static Status PreadFull(int fd, void* buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
      ssize_t rc = pread(fd, static_cast<uint8_t*>(buf) + done, len - done,
                         static_cast<off_t>(off + done));
      if (rc < 0) {
        if (errno == EINTR) continue;
        return Status::Io(std::string("ssd read: ") + strerror(errno));
      }
      if (rc == 0) return Status::Io("ssd read hit the end of the segment");
      done += static_cast<size_t>(rc);
    }
    return Status::OK();
  }

  static Status PwriteFull(int fd, const void* buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
      ssize_t rc = pwrite(fd, static_cast<const uint8_t*>(buf) + done, len - done,
                          static_cast<off_t>(off + done));
      if (rc < 0) {
        if (errno == EINTR) continue;
        return Status::Io(std::string("ssd write: ") + strerror(errno));
      }
      done += static_cast<size_t>(rc);
    }
    return Status::OK();
  }

  Op* BuildReadOp(uint64_t loc, void* dst, size_t n, Target target, IoDone done, IoOp* iop) {
    Op* op = new Op{this, loc, dst, n, done, GetBounce(), 0};
    iop->kind = IoOp::kRead;
    iop->fd = FdFor(loc);
    iop->buf = op->buf;
    iop->offset = OffsetOf(loc);
    iop->len = record_bytes_;
    iop->tier = static_cast<uint32_t>(TierKind::Ssd);
    iop->done = IoDone{&SsdTierImpl::OnIoDone, op};
    (void)target;
    return op;
  }

  void SubmitOneRead(uint64_t loc, void* dst, size_t n, Target target, IoDone done) {
    if (loc >= opt_.slots || n > opt_.page_bytes) {
      if (done.fn != nullptr) done.fn(done.ctx, EINVAL);
      return;
    }
    IoOp iop;
    Op* op = BuildReadOp(loc, dst, n, target, done, &iop);
    if (opt_.io == nullptr) {
      RunInline(op);
      return;
    }
    opt_.io->Submit(iop);
  }

  void RunInline(Op* op) {
    int status = 0;
    if (op->loc >= opt_.slots) {
      status = EINVAL;
    } else if (op->dst != nullptr) {
      Status st = PreadFull(FdFor(op->loc), op->buf, record_bytes_, OffsetOf(op->loc));
      if (!st.ok()) {
        status = st.code == StatusCode::Checksum ? kSsdChecksumError : EIO;
      } else {
        Status vst = ValidateAndCopy(op->buf, op->dst, op->n);
        if (!vst.ok()) status = vst.code == StatusCode::Checksum ? kSsdChecksumError : EIO;
      }
    } else {
      Status st = PwriteFull(FdFor(op->loc), op->buf, record_bytes_, OffsetOf(op->loc));
      if (!st.ok()) status = EIO;
    }
    Finish(op, status);
  }

  static void OnIoDone(void* ctx, int status) {
    Op* op = static_cast<Op*>(ctx);
    int err = status;
    if (err == 0 && op->dst != nullptr) {
      Status st = op->self->ValidateAndCopy(op->buf, op->dst, op->n);
      if (!st.ok()) err = st.code == StatusCode::Checksum ? kSsdChecksumError : EIO;
    }
    op->self->Finish(op, err);
  }

  void Finish(Op* op, int status) {
    PutBounce(op->buf);
    IoDone done = op->done;
    delete op;
    if (done.fn != nullptr) done.fn(done.ctx, status);
  }

  SsdTierOptions opt_;
  std::vector<int> fds_;
  bool o_direct_ = false;
  uint32_t record_bytes_;
  SlotBitmap bitmap_;
  std::mutex bounce_mu_;
  std::vector<uint8_t*> bounce_free_;
  std::vector<uint8_t*> bounce_all_;  // owns every buffer, in allocation order
};

}  // namespace

bool GdsAvailable() {
#ifdef KVFLOW_WITH_CUFILE
  return true;
#else
  return false;
#endif
}

std::unique_ptr<SsdTier> MakeSsdTier(const SsdTierOptions& opt, Status* st) {
  if (opt.dir.empty() || opt.page_bytes == 0 || opt.slots == 0) {
    if (st != nullptr) *st = Status::Invalid("ssd tier needs a directory, a page size and slots");
    return nullptr;
  }
  if (!MkdirP(opt.dir)) {
    if (st != nullptr) *st = Status::Io("cannot create the ssd directory: " + opt.dir);
    return nullptr;
  }

  uint32_t record_bytes = kSsdHeaderBytes + ((opt.page_bytes + kSsdHeaderBytes - 1) /
                                             kSsdHeaderBytes * kSsdHeaderBytes);
  uint32_t per_segment = opt.slots_per_segment == 0 ? 256 : opt.slots_per_segment;
  uint32_t segments = (opt.slots + per_segment - 1) / per_segment;

  std::vector<int> fds;
  bool o_direct = opt.o_direct;
  for (uint32_t s = 0; s < segments; ++s) {
    char name[64];
    snprintf(name, sizeof(name), "/seg-%06u.kvf", s);
    std::string path = opt.dir + name;
    int fd = -1;
    if (o_direct) {
      fd = open(path.c_str(), O_RDWR | O_CREAT | O_DIRECT, 0644);
      if (fd < 0 && errno == EINVAL) {
        // The filesystem does not support O_DIRECT; fall back for every segment.
        o_direct = false;
        fds.clear();
        s = static_cast<uint32_t>(-1);
        continue;
      }
    }
    if (fd < 0) fd = open(path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
      for (int f : fds) close(f);
      if (st != nullptr) *st = Status::Io(std::string("cannot open ") + path + ": " + strerror(errno));
      return nullptr;
    }
    uint32_t slots_here = std::min(per_segment, opt.slots - s * per_segment);
    uint64_t want = static_cast<uint64_t>(slots_here) * record_bytes;
    struct stat sb;
    if (fstat(fd, &sb) != 0) {
      close(fd);
      for (int f : fds) close(f);
      if (st != nullptr) *st = Status::Io("cannot stat a segment file");
      return nullptr;
    }
    if (static_cast<uint64_t>(sb.st_size) < want) {
      if (opt.preallocate) {
        posix_fallocate(fd, 0, static_cast<off_t>(want));
      }
      if (ftruncate(fd, static_cast<off_t>(want)) != 0) {
        close(fd);
        for (int f : fds) close(f);
        if (st != nullptr) *st = Status::Io("cannot size a segment file");
        return nullptr;
      }
    }
    fds.push_back(fd);
  }

  std::unique_ptr<SsdTierImpl> tier(new SsdTierImpl(opt, std::move(fds), o_direct));

  if (opt.io != nullptr) {
    // Fixed files and registered buffers remove a per-operation fd lookup and
    // buffer pin from the io_uring path. Both are optional: the engine keeps
    // working with plain descriptors when registration is refused.
    opt.io->RegisterFiles(tier->fds());
    std::vector<std::pair<void*, size_t>> bufs;
    for (uint8_t* b : tier->initial_bounce()) {
      bufs.emplace_back(b, static_cast<size_t>(record_bytes));
    }
    opt.io->RegisterBuffers(bufs);
  }

  if (st != nullptr) *st = Status::OK();
  return tier;
}

}  // namespace kvflow
