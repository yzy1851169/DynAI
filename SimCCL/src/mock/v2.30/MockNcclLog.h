/* 
*Copyright (c) 2024, Alibaba Group;
*Licensed under the Apache License, Version 2.0 (the "License");
*you may not use this file except in compliance with the License.
*You may obtain a copy of the License at

*   http://www.apache.org/licenses/LICENSE-2.0

*Unless required by applicable law or agreed to in writing, software
*distributed under the License is distributed on an "AS IS" BASIS,
*WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
*See the License for the specific language governing permissions and
*limitations under the License.
*/
#ifndef _MOCKNCCL_MOCKNCCLLOG_H_
#define _MOCKNCCL_MOCKNCCLLOG_H_
#include <iostream>
#include<sstream>
#include <fstream>
#include <string>
#include <cstdlib>
#include <cctype>
#include <mutex>
#include <chrono>
#include <iomanip>
#include <ctime>
#include <cstdarg>
#include <thread>

#define LOG_PATH  "/etc/astra-sim/"

enum class NcclLogLevel { DEBUG, INFO, WARNING,ERROR};

class MockNcclLog {
 private:
  static MockNcclLog* instance;
  static NcclLogLevel logLevel;
  static std::mutex mtx;
  static std::string LogName;
  std::ofstream logfile;
  // Accepts both numeric (0..3) and symbolic (DEBUG/INFO/WARNING/ERROR) levels.
  // The numeric form was previously read with atoi(), so the documented
  // "AS_LOG_LEVEL=ERROR" silently parsed to 0 (DEBUG) and enabled the full
  // per-event debug logging instead of disabling it.
  static NcclLogLevel ParseLogLevel(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return NcclLogLevel::INFO;
    std::string value(raw);
    for (size_t i = 0; i < value.size(); ++i) {
      value[i] = static_cast<char>(std::toupper(value[i]));
    }
    if (value == "DEBUG") return NcclLogLevel::DEBUG;
    if (value == "INFO") return NcclLogLevel::INFO;
    if (value == "WARNING" || value == "WARN") return NcclLogLevel::WARNING;
    if (value == "ERROR") return NcclLogLevel::ERROR;
    const int numeric = std::atoi(raw);
    if (numeric >= 0 && numeric <= 3) {
      return static_cast<NcclLogLevel>(numeric);
    }
    return NcclLogLevel::INFO;
  }
  MockNcclLog() {
    logLevel = ParseLogLevel(std::getenv("AS_LOG_LEVEL"));
    if (LogName.empty()) {
      // Avoid silently-disabled logging when set_log_name() was never called
      // (e.g. standalone mode): fall back to a sensible default log file.
      const char* logNameEnv = std::getenv("AS_LOG_NAME");
      LogName = logNameEnv ? std::string(logNameEnv) : std::string("simccl.log");
    }
    logfile.open(LogName, std::ios::app);
    if (!logfile.is_open()) {
      // The default location lives under /etc/astra-sim/, which is usually not
      // writable for non-root users. Fall back to the working directory instead
      // of silently dropping every log line.
      const size_t slash = LogName.find_last_of('/');
      if (slash != std::string::npos && slash + 1 < LogName.size()) {
        const std::string fallback = LogName.substr(slash + 1);
        logfile.clear();
        logfile.open(fallback, std::ios::app);
        if (logfile.is_open()) {
          LogName = fallback;
        }
      }
    }
    if (!logfile.is_open()) {
      std::cerr << "[MockNcclLog] WARNING: cannot open log file '" << LogName
                << "'; logging is disabled." << std::endl;
    }
  }
  std::string getCurrentTime() {
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    struct tm timeinfo;
    localtime_r(&now_c, &timeinfo);

    std::ostringstream oss;
    char buffer[80];
    std::strftime(buffer, 80, "%Y-%m-%d %X", &timeinfo);
    oss << buffer;
    return oss.str();
  }
 public:
  static MockNcclLog* getInstance() {
    // Function-local static: initialised once, no global mutex on every call.
    // The previous implementation locked a process-wide mutex on each of the
    // 3-6 call sites that run per packet/ack event.
    static MockNcclLog* inst = new MockNcclLog();
    return inst;
  }
  static void set_log_name(std::string log_name){
    LogName = LOG_PATH + log_name;
  }
  void writeLog(NcclLogLevel level, const char* format,...) {
    if (level >= logLevel) {
      std::string levelStr;
      switch (level) {
        case NcclLogLevel::DEBUG:
          levelStr = "DEBUG";
          break;
        case NcclLogLevel::INFO:
          levelStr = "INFO";
          break;
        case NcclLogLevel::WARNING:
          levelStr = "WARNING";
          break;
        case NcclLogLevel::ERROR:
          levelStr = "ERROR";
          break;
        default:
          levelStr = "UNKNOWN";
      }
      char buffer[256];
      va_list args;
      va_start(args, format);
      vsnprintf(buffer, sizeof(buffer), format, args);
      va_end(args);
      std::thread::id this_id = std::this_thread::get_id();
      std::lock_guard<std::mutex> lock(mtx);
      // '\n' instead of std::endl: flushing on every line dominates the cost
      // whenever DEBUG logging is enabled; the stream flushes on destruction.
      logfile << "[" << getCurrentTime() << "]"
              << "[" << levelStr << "] " << "["<< std::hex << this_id <<"]"<< buffer << '\n';
    }
  }
  ~MockNcclLog() {
        logfile.close();  
    }
};
#endif 
