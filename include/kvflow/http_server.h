// A very small HTTP/1.1 server for the observability dashboard.
//
// It exists so a running engine can be inspected with nothing but a browser:
// no framework, no dependencies, one thread per connection. It only serves
// GET, only reads the request line, and always closes the connection, which is
// all the dashboard's polling needs.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "kvflow/common.h"

namespace kvflow {

class HttpServer {
 public:
  // Fills `body` and `content_type` and returns true when the route exists.
  // Returning false produces a 404 JSON document.
  using Handler = std::function<bool(const std::string& path, const std::string& query,
                                     std::string* body, std::string* content_type)>;

  static std::unique_ptr<HttpServer> Create(const std::string& host, int port, Handler handler,
                                            Status* st);
  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  void Stop();
  int port() const { return port_; }

 private:
  HttpServer() = default;
  void AcceptLoop();
  void Serve(int fd);

  int listen_fd_ = -1;
  int port_ = 0;
  Handler handler_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<int> live_connections_{0};
};

}  // namespace kvflow
