#include "kvflow/http_server.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <cstdio>
#include <string>

namespace kvflow {
namespace {

constexpr int kMaxConnections = 32;

void SendAll(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t rc = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (rc <= 0) {
      if (rc < 0 && errno == EINTR) continue;
      return;
    }
    sent += static_cast<size_t>(rc);
  }
}

std::string UrlDecode(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
      };
      int hi = hex(s[i + 1]);
      int lo = hex(s[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>(hi * 16 + lo));
        i += 2;
        continue;
      }
    }
    out.push_back(s[i] == '+' ? ' ' : s[i]);
  }
  return out;
}

}  // namespace

std::unique_ptr<HttpServer> HttpServer::Create(const std::string& host, int port, Handler handler,
                                              Status* st) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    if (st != nullptr) *st = Status::Io(std::string("socket: ") + strerror(errno));
    return nullptr;
  }
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host.empty() || host == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    close(fd);
    if (st != nullptr) *st = Status::Invalid("http host must be an IPv4 address");
    return nullptr;
  }
  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (st != nullptr) *st = Status::Io(std::string("bind: ") + strerror(errno));
    close(fd);
    return nullptr;
  }
  if (listen(fd, 32) != 0) {
    if (st != nullptr) *st = Status::Io(std::string("listen: ") + strerror(errno));
    close(fd);
    return nullptr;
  }

  sockaddr_in bound;
  socklen_t len = sizeof(bound);
  int actual_port = port;
  if (getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
    actual_port = ntohs(bound.sin_port);
  }

  std::unique_ptr<HttpServer> s(new HttpServer());
  s->listen_fd_ = fd;
  s->port_ = actual_port;
  s->handler_ = std::move(handler);
  s->thread_ = std::thread([raw = s.get()] { raw->AcceptLoop(); });
  if (st != nullptr) *st = Status::OK();
  return s;
}

HttpServer::~HttpServer() { Stop(); }

void HttpServer::Stop() {
  if (stop_.exchange(true)) return;
  if (listen_fd_ >= 0) {
    shutdown(listen_fd_, SHUT_RDWR);
    close(listen_fd_);
    listen_fd_ = -1;
  }
  if (thread_.joinable()) thread_.join();
}

void HttpServer::AcceptLoop() {
  for (;;) {
    int fd = accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (errno == EINTR) continue;
      return;  // the listener was closed
    }
    if (stop_.load(std::memory_order_acquire)) {
      close(fd);
      return;
    }
    if (live_connections_.load(std::memory_order_relaxed) >= kMaxConnections) {
      close(fd);
      continue;
    }
    live_connections_.fetch_add(1, std::memory_order_relaxed);
    std::thread([this, fd] {
      Serve(fd);
      close(fd);
      live_connections_.fetch_sub(1, std::memory_order_relaxed);
    }).detach();
  }
}

void HttpServer::Serve(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

  std::string request;
  char buf[4096];
  size_t header_end = std::string::npos;
  while (request.size() < 64 * 1024) {
    ssize_t rc = recv(fd, buf, sizeof(buf), 0);
    if (rc <= 0) {
      if (rc < 0 && errno == EINTR) continue;
      return;
    }
    request.append(buf, static_cast<size_t>(rc));
    header_end = request.find("\r\n\r\n");
    if (header_end != std::string::npos) break;
  }
  if (header_end == std::string::npos) return;

  size_t line_end = request.find("\r\n");
  if (line_end == std::string::npos) return;
  std::string line = request.substr(0, line_end);
  size_t sp1 = line.find(' ');
  size_t sp2 = line.find(' ', sp1 == std::string::npos ? 0 : sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) return;
  std::string method = line.substr(0, sp1);
  std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);

  std::string path = target;
  std::string query;
  size_t q = target.find('?');
  if (q != std::string::npos) {
    path = target.substr(0, q);
    query = UrlDecode(target.substr(q + 1));
  }

  std::string body;
  std::string ctype = "application/json; charset=utf-8";
  int status = 200;
  if (method != "GET" && method != "HEAD") {
    status = 405;
    body = "{\"error\":\"method not allowed\"}";
  } else if (!handler_(path, query, &body, &ctype)) {
    status = 404;
    ctype = "application/json; charset=utf-8";
    body = "{\"error\":\"not found\"}";
  }

  const char* reason = status == 200 ? "OK" : (status == 404 ? "Not Found" : "Method Not Allowed");
  std::string head = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
  head += "Content-Type: " + ctype + "\r\n";
  head += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  head += "Access-Control-Allow-Origin: *\r\n";
  head += "Cache-Control: no-store\r\n";
  head += "Connection: close\r\n\r\n";
  SendAll(fd, head.data(), head.size());
  if (method != "HEAD") SendAll(fd, body.data(), body.size());
}

}  // namespace kvflow
