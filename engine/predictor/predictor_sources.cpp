// W4 prediction sources: scripted mock source and POSIX file/FIFO/pipe source
// with JSONL + simple-text line parsing.
#include "predictor/predictor_bridge.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace si {

// ---------------------------------------------------------------------------
// MockPredictionSource
// ---------------------------------------------------------------------------
void MockPredictionSource::enqueue(ExpertPredictionMap prediction, uint64_t step) {
    std::lock_guard<std::mutex> lk(mtx_);
    queue_.emplace_back(step, std::move(prediction));
}

bool MockPredictionSource::poll(ExpertPredictionMap & out, uint64_t & step) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (queue_.empty()) return false;
    step = queue_.front().first;
    out = std::move(queue_.front().second);
    queue_.pop_front();
    return true;
}

bool MockPredictionSource::eof() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return eof_ && queue_.empty();
}

void MockPredictionSource::markEof() {
    std::lock_guard<std::mutex> lk(mtx_);
    eof_ = true;
}

// ---------------------------------------------------------------------------
// FilePredictionSource parsing helpers
// ---------------------------------------------------------------------------
namespace {

std::string trim(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool extractInt(const std::string & s, const std::string & key, long & out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    if (p >= s.size() || (!std::isdigit(static_cast<unsigned char>(s[p])) && s[p] != '-'))
        return false;
    char * end = nullptr;
    out = std::strtol(s.c_str() + p, &end, 10);
    return end != s.c_str() + p;
}

bool extractIntArray(const std::string & s, const std::string & key, std::vector<int> & out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p = s.find('[', p + pat.size());
    if (p == std::string::npos) return false;
    const size_t q = s.find(']', p + 1);
    if (q == std::string::npos) return false;
    const std::string body = s.substr(p + 1, q - p - 1);
    size_t i = 0;
    while (i < body.size()) {
        while (i < body.size() &&
               (std::isspace(static_cast<unsigned char>(body[i])) || body[i] == ','))
            ++i;
        if (i >= body.size()) break;
        char * end = nullptr;
        const long v = std::strtol(body.c_str() + i, &end, 10);
        if (end == body.c_str() + i) break;
        out.push_back(static_cast<int>(v));
        i = static_cast<size_t>(end - body.c_str());
    }
    return true;
}

} // namespace

bool FilePredictionSource::parseLine(const std::string & line_in,
                                     ExpertPredictionMap & out, uint64_t & step) {
    const std::string line = trim(line_in);
    if (line.empty() || line[0] == '#') return false;
    step = 0;

    if (line[0] == '{') {
        long layer = -1, step_v = 0;
        std::vector<int> tops;
        if (!extractInt(line, "layer", layer) || layer < 0) return false;
        if (!extractIntArray(line, "top", tops)) return false;
        extractInt(line, "step", step_v);
        step = static_cast<uint64_t>(std::max(0L, step_v));
        std::vector<uint16_t> experts;
        experts.reserve(tops.size());
        for (int e : tops)
            if (e >= 0) experts.push_back(static_cast<uint16_t>(e));
        out[static_cast<int>(layer)] = std::move(experts);
        return true;
    }

    // Simple text format: "<layer>:<e1>,<e2>,..." (whitespace tolerant).
    const size_t colon = line.find(':');
    if (colon == std::string::npos) return false;
    const std::string left = trim(line.substr(0, colon));
    const std::string right = trim(line.substr(colon + 1));
    char * end = nullptr;
    const long layer = std::strtol(left.c_str(), &end, 10);
    if (end == left.c_str() || layer < 0) return false;
    std::vector<uint16_t> experts;
    size_t i = 0;
    while (i < right.size()) {
        while (i < right.size() &&
               (std::isspace(static_cast<unsigned char>(right[i])) || right[i] == ','))
            ++i;
        if (i >= right.size()) break;
        const long e = std::strtol(right.c_str() + i, &end, 10);
        if (end == right.c_str() + i) break;
        if (e >= 0) experts.push_back(static_cast<uint16_t>(e));
        i = static_cast<size_t>(end - right.c_str());
    }
    if (experts.empty()) return false;
    out[static_cast<int>(layer)] = std::move(experts);
    return true;
}

FilePredictionSource::FilePredictionSource(const std::string & path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
    if (fd_ < 0)
        throw std::runtime_error("FilePredictionSource: cannot open " + path + ": " +
                                 std::strerror(errno));
    struct stat st{};
    is_fifo_ = (::fstat(fd_, &st) == 0 && S_ISFIFO(st.st_mode));
}

FilePredictionSource::~FilePredictionSource() {
    if (fd_ >= 0) ::close(fd_);
}

bool FilePredictionSource::readAvailable() {
    if (fd_ < 0) return false;
    bool got_any = false;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fd_, buf, sizeof(buf));
        if (n > 0) {
            got_any = true;
            line_buf_.append(buf, static_cast<size_t>(n));
            continue;
        }
        if (n == 0) {
            // Regular file: permanent EOF (poll() re-opens tail-follow).
            // FIFO: read() returns 0 while no writer is currently attached
            // (including before the first writer opens); a later writer may
            // connect, so this must NOT latch terminal eof_.
            if (!is_fifo_) eof_ = true;
            break;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        if (errno == EINTR) continue;
        if (!is_fifo_) eof_ = true;
        break;
    }
    // Split complete lines; keep a partial trailing line.
    size_t nl;
    while ((nl = line_buf_.find('\n')) != std::string::npos) {
        const std::string raw = line_buf_.substr(0, nl);
        line_buf_.erase(0, nl + 1);
        ExpertPredictionMap m;
        uint64_t step = 0;
        if (parseLine(raw, m, step)) {
            last_step_ = step;
            queue_.emplace_back(step, std::move(m));
        }
    }
    return got_any || !queue_.empty();
}

bool FilePredictionSource::poll(ExpertPredictionMap & out, uint64_t & step) {
    if (queue_.empty()) {
        if (is_fifo_) {
            // FIFO is a long-lived stream; always retry reads so a writer
            // connecting after an early zero-read is not lost.
            readAvailable();
        } else if (eof_) {
            // Tail-follow regular files: a writer may append after EOF.
            eof_ = false;
            readAvailable();
        } else {
            readAvailable();
        }
    }
    if (queue_.empty()) return false;
    step = queue_.front().first;
    out = std::move(queue_.front().second);
    queue_.pop_front();
    return true;
}

bool FilePredictionSource::eof() const {
    return eof_ && queue_.empty();
}

} // namespace si
