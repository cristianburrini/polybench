#pragma once
// SPDX-License-Identifier: MIT
// polybench: Minimal zero-dependency JSON value, parser, and emitter.

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace polybench {

class JsonValue {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    JsonValue() : type_(Type::Null) {}
    JsonValue(std::nullptr_t) : type_(Type::Null) {}
    JsonValue(bool b) : type_(Type::Bool), b_(b) {}
    JsonValue(int v) : type_(Type::Number), n_(static_cast<double>(v)) {}
    JsonValue(std::int64_t v) : type_(Type::Number), n_(static_cast<double>(v)) {}
    JsonValue(std::uint64_t v) : type_(Type::Number), n_(static_cast<double>(v)) {}
    JsonValue(double v) : type_(Type::Number), n_(v) {}
    JsonValue(const char* s) : type_(Type::String), s_(s ? s : "") {}
    JsonValue(std::string s) : type_(Type::String), s_(std::move(s)) {}
    JsonValue(std::vector<JsonValue> arr) : type_(Type::Array), a_(std::move(arr)) {}
    JsonValue(std::map<std::string, JsonValue> obj) : type_(Type::Object), o_(std::move(obj)) {}

    static JsonValue array() { return JsonValue(std::vector<JsonValue>{}); }
    static JsonValue object() { return JsonValue(std::map<std::string, JsonValue>{}); }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool def = false) const { return is_bool() ? b_ : def; }
    double as_double(double def = 0.0) const { return is_number() ? n_ : def; }
    std::int64_t as_int(std::int64_t def = 0) const {
        return is_number() ? static_cast<std::int64_t>(n_) : def;
    }
    const std::string& as_string() const {
        static const std::string empty;
        return is_string() ? s_ : empty;
    }
    std::string as_string_or(const std::string& def) const { return is_string() ? s_ : def; }
    const std::vector<JsonValue>& as_array() const {
        static const std::vector<JsonValue> empty;
        return is_array() ? a_ : empty;
    }
    std::vector<JsonValue>& as_array_mut() {
        if (!is_array()) { type_ = Type::Array; a_.clear(); }
        return a_;
    }
    const std::map<std::string, JsonValue>& as_object() const {
        static const std::map<std::string, JsonValue> empty;
        return is_object() ? o_ : empty;
    }
    std::map<std::string, JsonValue>& as_object_mut() {
        if (!is_object()) { type_ = Type::Object; o_.clear(); }
        return o_;
    }

    bool has(const std::string& k) const {
        return is_object() && o_.find(k) != o_.end();
    }
    const JsonValue& at(const std::string& k) const {
        static const JsonValue null_v;
        if (!is_object()) return null_v;
        auto it = o_.find(k);
        return it == o_.end() ? null_v : it->second;
    }
    JsonValue& operator[](const std::string& k) {
        if (!is_object()) { type_ = Type::Object; o_.clear(); }
        return o_[k];
    }
    void push_back(JsonValue v) { as_array_mut().push_back(std::move(v)); }

    std::vector<std::string> as_string_list() const {
        std::vector<std::string> out;
        if (!is_array()) return out;
        for (const auto& item : a_) {
            if (item.is_string()) out.push_back(item.as_string());
        }
        return out;
    }

    static std::string escape_string(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 2);
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
        return out;
    }

    std::string dump(int indent = -1, int depth = 0) const {
        switch (type_) {
            case Type::Null: return "null";
            case Type::Bool: return b_ ? "true" : "false";
            case Type::Number: {
                if (!std::isfinite(n_)) return "null";
                double ip = 0.0;
                if (std::modf(n_, &ip) == 0.0 && std::fabs(n_) < 9e15) {
                    return std::to_string(static_cast<std::int64_t>(n_));
                }
                std::ostringstream oss;
                oss << std::setprecision(17) << n_;
                return oss.str();
            }
            case Type::String: return escape_string(s_);
            case Type::Array: {
                if (a_.empty()) return "[]";
                std::string out = "[";
                for (std::size_t i = 0; i < a_.size(); ++i) {
                    if (i > 0) out += ",";
                    if (indent >= 0) {
                        out += "\n" + std::string(static_cast<std::size_t>((depth + 1) * indent), ' ');
                    }
                    out += a_[i].dump(indent, depth + 1);
                }
                if (indent >= 0) {
                    out += "\n" + std::string(static_cast<std::size_t>(depth * indent), ' ');
                }
                out += "]";
                return out;
            }
            case Type::Object: {
                if (o_.empty()) return "{}";
                std::string out = "{";
                std::size_t idx = 0;
                for (const auto& kv : o_) {
                    if (idx++ > 0) out += ",";
                    if (indent >= 0) {
                        out += "\n" + std::string(static_cast<std::size_t>((depth + 1) * indent), ' ');
                    }
                    out += escape_string(kv.first);
                    out += (indent >= 0 ? ": " : ":");
                    out += kv.second.dump(indent, depth + 1);
                }
                if (indent >= 0) {
                    out += "\n" + std::string(static_cast<std::size_t>(depth * indent), ' ');
                }
                out += "}";
                return out;
            }
        }
        return "null";
    }

    static JsonValue parse(const std::string& text) {
        Parser p(text);
        JsonValue v = p.parse_value();
        p.skip_ws();
        if (p.pos != text.size()) {
            throw std::runtime_error("Trailing characters in JSON");
        }
        return v;
    }

private:
    struct Parser {
        const std::string& s;
        std::size_t pos = 0;
        explicit Parser(const std::string& str) : s(str) {}

        void skip_ws() {
            while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
                ++pos;
            }
        }
        char peek() {
            skip_ws();
            if (pos >= s.size()) throw std::runtime_error("Unexpected end of JSON");
            return s[pos];
        }
        JsonValue parse_value() {
            char c = peek();
            if (c == '{') return parse_object();
            if (c == '[') return parse_array();
            if (c == '"') return JsonValue(parse_string());
            if (c == 't') { expect("true"); return JsonValue(true); }
            if (c == 'f') { expect("false"); return JsonValue(false); }
            if (c == 'n') { expect("null"); return JsonValue(nullptr); }
            return parse_number();
        }
        void expect(const char* lit) {
            for (const char* p = lit; *p; ++p) {
                if (pos >= s.size() || s[pos++] != *p) {
                    throw std::runtime_error(std::string("Expected ") + lit);
                }
            }
        }
        std::string parse_string() {
            if (s[pos++] != '"') throw std::runtime_error("Expected '\"'");
            std::string out;
            while (pos < s.size()) {
                char c = s[pos++];
                if (c == '"') return out;
                if (c == '\\') {
                    if (pos >= s.size()) throw std::runtime_error("Unterminated escape");
                    char e = s[pos++];
                    switch (e) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            if (pos + 4 > s.size()) throw std::runtime_error("Bad \\u escape");
                            unsigned code = static_cast<unsigned>(std::stoul(s.substr(pos, 4), nullptr, 16));
                            pos += 4;
                            if (code < 0x80) out.push_back(static_cast<char>(code));
                            else if (code < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                            }
                            break;
                        }
                        default: out.push_back(e); break;
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw std::runtime_error("Unterminated JSON string");
        }
        JsonValue parse_number() {
            const char* start = s.c_str() + pos;
            char* end = nullptr;
            double v = std::strtod(start, &end);
            if (end == start) throw std::runtime_error("Invalid JSON number");
            pos = static_cast<std::size_t>(end - s.c_str());
            return JsonValue(v);
        }
        JsonValue parse_array() {
            ++pos; // '['
            JsonValue arr = JsonValue::array();
            if (peek() == ']') { ++pos; return arr; }
            for (;;) {
                arr.push_back(parse_value());
                char c = peek();
                if (c == ']') { ++pos; return arr; }
                if (c != ',') throw std::runtime_error("Expected ',' or ']'");
                ++pos;
            }
        }
        JsonValue parse_object() {
            ++pos; // '{'
            JsonValue obj = JsonValue::object();
            if (peek() == '}') { ++pos; return obj; }
            for (;;) {
                if (peek() != '"') throw std::runtime_error("Expected string key");
                std::string k = parse_string();
                if (peek() != ':') throw std::runtime_error("Expected ':'");
                ++pos;
                obj[k] = parse_value();
                char c = peek();
                if (c == '}') { ++pos; return obj; }
                if (c != ',') throw std::runtime_error("Expected ',' or '}'");
                ++pos;
            }
        }
    };

    Type type_ = Type::Null;
    bool b_ = false;
    double n_ = 0.0;
    std::string s_;
    std::vector<JsonValue> a_;
    std::map<std::string, JsonValue> o_;
};

} // namespace polybench
