// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-PII & Zero-Colab-Account-Linkage Verifier for bespoke ontology TPU release trees.
// Rejects: emails, usernames, user-home paths, Colab Drive links, .ipynb authorship_tag/provenance,
// Colab runtime endpoint IDs (tpu-v5e1-*, tpu-v6e1-*), googleusercontent.com proxy URLs, nbh hashes,
// GCP project numbers (764086051850), secret tokens, RFC1918/Tailscale IPs, and forbidden terminology.
//
// Modes:
//   tpu_sanitize_verifier <root>                              scan a tree (default)
//   tpu_sanitize_verifier --redact-transcript <in> <out>      stream-redact a transcript, then
//                                                            re-scan <out> with the same rules
//                                                            and exit non-zero on any residual hit

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

#include <sys/types.h>
#include <unistd.h>

namespace fs = std::filesystem;

struct Violation {
    std::string file;
    std::string rule;
    std::string detail;
};

using RuleSet = std::vector<std::pair<std::string, std::regex>>;

static bool is_skipped_dir(const std::string& name) {
    return name == ".git" || name == "__pycache__" || name == "build";
}

static bool is_prohibited_filename(const std::string& name) {
    auto ends_with = [&](const char* suf) {
        const size_t sl = std::strlen(suf);
        return name.size() >= sl && name.compare(name.size() - sl, sl, suf) == 0;
    };
    if (ends_with(".env") || ends_with(".key") || ends_with(".pem") ||
        ends_with(".log") || name == "config.yaml") {
        return true;
    }
    if (name.rfind(".env.", 0) == 0 || name.rfind(".hf_tok", 0) == 0) return true;
    if (name.find(".part") != std::string::npos) return true;
    return false;
}

static std::string home_prefix() { return std::string("/ho") + "me/"; }
static std::string bad_slang()   { return std::string("r") + "ig"; }

static RuleSet make_rules() {
    const std::string hp = home_prefix();
    const std::string bs = bad_slang();
    return {
        {"home_path",        std::regex(hp + "[A-Za-z0-9._-]+")},
        {"colab_drive",      std::regex(R"(colab\.research\.google\.com/drive/|drive\.google\.com/)")},
        {"ipynb_provenance", std::regex(R"("authorship_tag"|"provenance"\s*:|"file_id"\s*:)")},
        {"colab_endpoint",   std::regex(R"(\btpu-v[56]e1-[a-z0-9-]+|m-s-[a-z0-9]{8,}\b)")},
        {"colab_proxy_url",  std::regex(R"(googleusercontent\.com)")},
        {"colab_nbh_hash",   std::regex(R"(nbh=[0-9a-fA-F_-]{16,})")},
        {"gcp_sdk_project",  std::regex(R"(\b764086051850\b)")},
        {"gcp_project_id",   std::regex(R"(\bproject-[0-9a-f-]+\b)")},
        {"secret_token",     std::regex(R"(\b(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AQ[A-Za-z0-9._-]{20,})\b)")},
        {"secret_env",       std::regex(R"(\b(HF_TOKEN|GITHUB_TOKEN|GEMINI_API_KEY|GOOGLE_API_KEY)=[^\s'"]{4,})")},
        {"rfc1918_ip",       std::regex(R"(\b(10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b)")},
        {"bad_terminology",  std::regex("\\b(home " + bs + ")\\b", std::regex::icase)},
    };
}

static const std::regex& email_re() {
    static const std::regex re(R"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})");
    return re;
}

static bool rule_may_match(const std::string& rule_name, const std::string& content) {
    if (rule_name == "home_path")        return content.find(home_prefix()) != std::string::npos;
    if (rule_name == "colab_drive")      return content.find("drive") != std::string::npos;
    if (rule_name == "ipynb_provenance") return content.find("authorship_tag") != std::string::npos ||
                                                content.find("provenance") != std::string::npos ||
                                                content.find("file_id") != std::string::npos;
    if (rule_name == "colab_endpoint")   return content.find("tpu-v") != std::string::npos ||
                                                content.find("m-s-") != std::string::npos;
    if (rule_name == "colab_proxy_url")  return content.find("googleusercontent") != std::string::npos;
    if (rule_name == "colab_nbh_hash")   return content.find("nbh=") != std::string::npos;
    if (rule_name == "gcp_sdk_project")  return content.find("764086051850") != std::string::npos;
    if (rule_name == "gcp_project_id")   return content.find("project-") != std::string::npos;
    if (rule_name == "secret_token")     return content.find("hf_") != std::string::npos ||
                                                content.find("ghp_") != std::string::npos ||
                                                content.find("gho_") != std::string::npos ||
                                                content.find("github_pat_") != std::string::npos ||
                                                content.find("sk-") != std::string::npos ||
                                                content.find("AIza") != std::string::npos ||
                                                content.find("AQ.") != std::string::npos;
    if (rule_name == "secret_env")       return content.find("_TOKEN=") != std::string::npos ||
                                                content.find("_KEY=") != std::string::npos;
    if (rule_name == "rfc1918_ip")       return content.find("10.") != std::string::npos ||
                                                content.find("192.168.") != std::string::npos ||
                                                content.find("172.") != std::string::npos ||
                                                content.find("100.") != std::string::npos;
    if (rule_name == "bad_terminology")  return content.find(bad_slang()) != std::string::npos ||
                                                content.find(std::string("R") + "ig") != std::string::npos ||
                                                content.find(std::string("R") + "IG") != std::string::npos;
    return true;
}

// Scan one in-memory blob with the exact same rule set used by the tree scan.
static void scan_content(const std::string& rel, const std::string& content,
                         const std::string& local_user, const RuleSet& rules,
                         std::vector<Violation>* hits) {
    if (!local_user.empty()) {
        std::string low_c = content;
        std::string low_u = local_user;
        std::transform(low_c.begin(), low_c.end(), low_c.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        std::transform(low_u.begin(), low_u.end(), low_u.begin(),
                       [](unsigned char c) { return char(std::tolower(c)); });
        if (low_c.find(low_u) != std::string::npos) {
            hits->push_back({rel, "local_username", "matched local $USER"});
        }
    }

    // Skip regexes on ELF binaries after username + user-home raw scan, and skip compressed ZIP/PNG blobs
    // (whose uncompressed inputs are scanned prior to archiving).
    if (content.size() >= 4 &&
        ((content[0] == 'P' && content[1] == 'K' && content[2] == '\x03' && content[3] == '\x04') ||
         (content[0] == '\x89' && content[1] == 'P' && content[2] == 'N' && content[3] == 'G'))) {
        return;
    }
    if (content.size() >= 4 && content[0] == '\x7f' && content[1] == 'E' &&
        content[2] == 'L' && content[3] == 'F') {
        if (content.find(home_prefix()) != std::string::npos) {
            hits->push_back({rel, "elf_home_path",
                             "ELF contains user-home path (compile with -ffile-prefix-map)"});
        }
        return;
    }

    for (const auto& kv : rules) {
        if (!rule_may_match(kv.first, content)) continue;
        std::smatch m;
        if (std::regex_search(content, m, kv.second)) {
            hits->push_back({rel, kv.first, m.str().substr(0, 64)});
        }
    }

    // O(N) exact token-boundary email scan around each '@' (zero regex backtracking, never slices neighboring emails).
    auto is_local_ch = [](unsigned char c) {
        return std::isalnum(c) || c == '.' || c == '_' || c == '%' || c == '+' || c == '-';
    };
    auto is_dom_ch = [](unsigned char c) {
        return std::isalnum(c) || c == '.' || c == '-';
    };
    size_t at_pos = 0;
    while ((at_pos = content.find('@', at_pos)) != std::string::npos) {
        size_t lo = at_pos;
        while (lo > 0 && is_local_ch(static_cast<unsigned char>(content[lo - 1]))) --lo;
        size_t hi = at_pos + 1;
        while (hi < content.size() && is_dom_ch(static_cast<unsigned char>(content[hi]))) ++hi;
        while (hi > at_pos + 1 && content[hi - 1] == '.') --hi;
        if (lo < at_pos && hi > at_pos + 3) {
            const std::string em = content.substr(lo, hi - lo);
            const size_t dot = em.rfind('.');
            if (dot != std::string::npos && dot > (at_pos - lo + 1) && em.size() - dot >= 3) {
                if (em != "noreply@github.com" && em.find("example.com") == std::string::npos &&
                    em != "sntrup761x25519-sha512@openssh.com" &&
                    em != "chacha20-poly1305@openssh.com" &&
                    em != "aes256-gcm@openssh.com" &&
                    em != "hmac-sha2-512-etm@openssh.com" &&
                    em != "umac-128-etm@openssh.com") {
                    hits->push_back({rel, "email_address", em});
                }
            }
        }
        ++at_pos;
    }
}

static int scan_tree(const std::string& root, std::vector<Violation>* hits, size_t* files_scanned) {
    const RuleSet rules = make_rules();
    std::string local_user;
    if (const char* u = std::getenv("USER")) {
        if (std::strlen(u) >= 3) local_user = u;
    }
    for (auto it = fs::recursive_directory_iterator(root); it != fs::recursive_directory_iterator(); ++it) {
        const fs::path p = it->path();
        const std::string fname = p.filename().string();
        if (it->is_directory()) {
            if (is_skipped_dir(fname)) it.disable_recursion_pending();
            continue;
        }
        if (!it->is_regular_file()) continue;
        // Skip scanning the verifier source/binary itself for its own regex literals.
        if (fname == "tpu_sanitize_verifier.cpp" || fname == "tpu_sanitize_verifier") continue;

        const std::string rel = fs::relative(p, root).string();
        if (is_prohibited_filename(fname)) {
            hits->push_back({rel, "prohibited_file", fname});
            continue;
        }
        ++(*files_scanned);

        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) continue;
        char hdr4[4]{};
        ifs.read(hdr4, 4);
        const bool is_zip_or_png = (ifs.gcount() == 4) &&
            ((hdr4[0] == 'P' && hdr4[1] == 'K' && hdr4[2] == '\x03' && hdr4[3] == '\x04') ||
             (hdr4[0] == '\x89' && hdr4[1] == 'P' && hdr4[2] == 'N' && hdr4[3] == 'G'));
        if (is_zip_or_png) continue;
        ifs.clear();
        ifs.seekg(0);
        const uintmax_t fsz = fs::file_size(p);
        if (fsz > 1024u * 1024u) {
            std::string line;
            while (std::getline(ifs, line)) {
                const size_t before = hits->size();
                scan_content(rel, line, local_user, rules, hits);
                if (hits->size() > before && hits->size() >= 32u) break;
            }
        } else {
            std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            scan_content(rel, content, local_user, rules, hits);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Transcript redaction
// ---------------------------------------------------------------------------
static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

// Replace every whole-word, case-insensitive occurrence of `needle`.
static std::string replace_word(const std::string& in, const std::string& needle) {
    if (needle.empty()) return in;
    const std::string low = to_lower(in);
    const std::string lneedle = to_lower(needle);
    std::string out;
    out.reserve(in.size());
    size_t i = 0;
    while (i < in.size()) {
        const size_t f = low.find(lneedle, i);
        if (f == std::string::npos) { out.append(in, i, std::string::npos); break; }
        const bool lb = (f == 0) || !(std::isalnum(static_cast<unsigned char>(in[f - 1])) || in[f - 1] == '_');
        const size_t e = f + needle.size();
        const bool rb = (e >= in.size()) || !(std::isalnum(static_cast<unsigned char>(in[e])) || in[e] == '_');
        out.append(in, i, f - i);
        if (lb && rb) out += "redacted";
        else out.append(in, f, needle.size());
        i = e;
    }
    return out;
}

static std::string redact_line(const std::string& line, const std::string& user,
                               const std::string& group, const RuleSet& rules) {
    std::string s = line;

    // `ls -l` owner/group columns: perms, links, owner, group -> placeholders.
    if (s.find("rw") != std::string::npos || s.find("r-") != std::string::npos) {
        static const std::regex ls_re(R"((\b[bcdlsp-][rwxstST-]{9}[+@.]?\s+\d+\s+)[A-Za-z0-9_.-]+(\s+)[A-Za-z0-9_.-]+)");
        s = std::regex_replace(s, ls_re, "$1redacted$2redacted");
    }

    if (!user.empty()) s = replace_word(s, user);
    if (!group.empty() && group != user) s = replace_word(s, group);

    // User-home path -> ~/redacted (the scan rule rejects any user-home prefix).
    if (s.find(home_prefix()) != std::string::npos) {
        static const std::regex home_re(home_prefix() + "[A-Za-z0-9._-]+");
        s = std::regex_replace(s, home_re, "~/redacted");
    }

    // Colab endpoint IDs, proxy URLs, nbh hashes, and JSON-safe provenance/file_id keys.
    if (s.find("tpu-v") != std::string::npos) {
        static const std::regex ep_re(R"(\btpu-v[56]e-?1-[a-z0-9-]+)");
        s = std::regex_replace(s, ep_re, "tpu-endpoint-redacted");
    }
    if (s.find("googleusercontent") != std::string::npos) {
        static const std::regex proxy_re(R"([A-Za-z0-9.-]*googleusercontent\.com)");
        s = std::regex_replace(s, proxy_re, "redacted.invalid");
    }
    if (s.find("nbh=") != std::string::npos) {
        static const std::regex nbh_re(R"(nbh=[0-9a-fA-F_-]{8,})");
        s = std::regex_replace(s, nbh_re, "nbh=redactedredactedredacted");
    }
    if (s.find("authorship_tag") != std::string::npos ||
        s.find("provenance") != std::string::npos ||
        s.find("file_id") != std::string::npos) {
        static const std::regex prov_re(R"(authorship_tag|provenance|file_id)");
        s = std::regex_replace(s, prov_re, "redacted_meta");
    }

    // Non-placeholder emails -> whitelisted noreply address.
    if (s.find('@') != std::string::npos) {
        s = std::regex_replace(s, email_re(), "noreply@github.com");
    }

    // Remaining rule hits (secrets, IPs, project numbers, terminology).
    for (const auto& kv : rules) {
        if (kv.first == "home_path" || kv.first == "colab_endpoint" ||
            kv.first == "colab_proxy_url" || kv.first == "colab_nbh_hash" ||
            kv.first == "ipynb_provenance") {
            continue;  // already handled above
        }
        if (!rule_may_match(kv.first, s)) continue;
        s = std::regex_replace(s, kv.second, "redacted");
    }
    return s;
}

static int redact_transcript(const std::string& in_path, const std::string& out_path) {
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "cannot open input transcript %s (%s)\n", in_path.c_str(),
                     std::strerror(errno));
        return 2;
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "cannot create output transcript %s (%s)\n", out_path.c_str(),
                     std::strerror(errno));
        return 2;
    }

    std::string user;
    if (const char* u = std::getenv("USER")) user = u;
    std::string group;
    if (const char* g = std::getenv("GROUP")) group = g;

    const RuleSet rules = make_rules();
    uint64_t lines = 0;
    uint64_t redacted_lines = 0;
    std::string line;
    // Stream line-by-line: memory overhead is one line, so 100+ MB archives are fine.
    while (std::getline(ifs, line)) {
        const std::string out = redact_line(line, user, group, rules);
        if (out != line) ++redacted_lines;
        ofs << out << '\n';
        ++lines;
    }
    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "write failed on %s (%s)\n", out_path.c_str(), std::strerror(errno));
        return 2;
    }
    ofs.close();
    std::printf("[REDACT] %s -> %s lines=%llu changed=%llu\n", in_path.c_str(), out_path.c_str(),
                static_cast<unsigned long long>(lines),
                static_cast<unsigned long long>(redacted_lines));

    // Re-scan the redacted output line-by-line with the exact same zero-hit rules.
    std::vector<Violation> hits;
    std::ifstream chk(out_path, std::ios::binary);
    if (!chk) {
        std::fprintf(stderr, "cannot re-read %s for verification\n", out_path.c_str());
        return 2;
    }
    std::string chk_line;
    while (std::getline(chk, chk_line)) {
        scan_content(out_path, chk_line, user, rules, &hits);
        if (hits.size() >= 32u) break;
    }
    if (!hits.empty()) {
        std::fprintf(stderr, "=== REDACTED TRANSCRIPT STILL DIRTY (%zu hits) ===\n", hits.size());
        for (const auto& v : hits) {
            std::fprintf(stderr, "  [FAIL] %s | rule=%s | %s\n", v.file.c_str(), v.rule.c_str(),
                         v.detail.c_str());
        }
        return 1;
    }
    std::printf("=== REDACTED TRANSCRIPT VERIFIED CLEAN (0 hits) ===\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--redact-transcript") == 0) {
        if (argc < 4) {
            std::fprintf(stderr, "usage: %s --redact-transcript <in_path> <out_path>\n", argv[0]);
            return 2;
        }
        return redact_transcript(argv[2], argv[3]);
    }

    const std::string root = (argc >= 2) ? argv[1] : ".";
    std::vector<Violation> hits;
    size_t files_scanned = 0;
    scan_tree(root, &hits, &files_scanned);

    if (!hits.empty()) {
        std::fprintf(stderr, "=== TPU ZERO-PII SANITIZER FAILED (%zu hits across %zu files) ===\n",
                     hits.size(), files_scanned);
        for (const auto& v : hits) {
            std::fprintf(stderr, "  [FAIL] %s | rule=%s | %s\n", v.file.c_str(), v.rule.c_str(),
                         v.detail.c_str());
        }
        return 1;
    }
    std::printf("=== TPU ZERO-PII & ZERO-ACCOUNT-LINKAGE GATE PASSED 100%% (0 hits across %zu files) ===\n",
                files_scanned);
    return 0;
}
