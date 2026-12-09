// Target-only branch verification on Windows x64, using llama.cpp b13077's C ABI.
// In an x64 Native Tools prompt, with the matching llama.cpp source tree:
// cl /nologo /std:c++17 /EHsc /O2 /MD /DNOMINMAX /I"%LLAMA_SRC%\include" /I"%LLAMA_SRC%\ggml\include" experiments\probe_gguf_branches.cpp
// probe_gguf_branches.exe <b13077-CUDA-DLL-dir> <Huihui-E4B-Q4_K.gguf> <cases.txt> <new.csv> [--gpu-argmax | --guard-margin THRESHOLD]
// The CUDA release and its CUDA runtime DLLs must be in the same directory.
// Input: one whitespace-separated case per line, as in docs/measurements/gguf-branch-cases.txt.
// Columns: case_id, zero-based round, N, N parent token IDs (last is the pending root),
// three distinct first choices, three distinct second choices conditioned on first choice 0.
// Each token ID is in [0, 262143]. 2 <= N <= 4090. The shared cache holds N-1 prefix rows
// plus up to seven tree rows, rounded up to 256 with a minimum of 512 (maximum 4096).
// Each width gets two warmups and six timed calls. sync_ms times decode through synchronization,
// including the backend's output transfer. By default with_argmax_ms also times the CPU vocabulary scans.
// With --gpu-argmax, sync_ms includes GPU greedy selection and fetching its one-token output.
// with_argmax_ms additionally times reading each packed row's ID through the public API.
// Checks of sampler output counts follow the timed interval. The probe does not measure bus bytes.
// The scalar reference always uses CPU argmax on full float logits.
// Prefill, KV restore, tree preparation, draft proposal and output selection are outside the timer.
// Rows contain zero-based winning ranks (-1 if absent) and node argmax IDs (-1 if untested).
// --guard-margin instead writes paired width-seven plain and guard rows. The first case
// is recorded (no excluded warm-up); subsequent cases alternate the order. After an
// untimed shared prefill, full_ms includes KV restore, batch setup, decode, host
// selection and any scalar retry. after_setup_ms starts just before the packed decode.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "llama.h"
#include <windows.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
using Tokens = std::vector<llama_token>;
using NodeTokens = std::array<llama_token, 7>;  // root, three firsts, three seconds under first[0]

template<class T> T symbol(HMODULE module, const char * name) {
    auto ptr = GetProcAddress(module, name);
    if (!ptr) throw std::runtime_error(std::string("missing export ") + name);
    return reinterpret_cast<T>(ptr);
}

template<class F> struct OnExit { F action; ~OnExit() { action(); } };
template<class F> OnExit(F) -> OnExit<F>;

// Greedy leaves its input in data->logits. The b13077 backend copies every non-null
// sampler output to the host. Keep the computed ID as the only output of this chain.
llama_sampler_i id_only_interface() {
    llama_sampler_i iface{};
    iface.name = [](const llama_sampler *) { return "id-only"; };
    iface.apply = [](llama_sampler *, llama_token_data_array *) {};
    iface.backend_init = [](llama_sampler *, ggml_backend_buffer_type_t, uint32_t) { return true; };
    iface.backend_apply = [](llama_sampler *, ggml_context *, ggml_cgraph *, llama_sampler_data * data) {
        if (data->sampled) {
            data->logits = nullptr;
            data->probs = nullptr;
            data->candidates = nullptr;
        }
    };
    return iface;
}

struct Case { std::string id; int round; Tokens parent; NodeTokens nodes; };
std::vector<Case> read_cases(const fs::path & file) {
    std::ifstream in(file);
    std::vector<Case> cases;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream row(line);
        Case c;
        int n;
        if (!(row >> c.id >> c.round >> n) || c.round < 0 || n < 2 || n > 4090 ||
            c.id.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_") != std::string::npos)
            throw std::runtime_error("invalid case header");
        auto token = [&]() {
            int t;
            if (!(row >> t) || t < 0 || t >= 262144) throw std::runtime_error("invalid token ID");
            return llama_token(t);
        };
        for (int i = 0; i < n; ++i) c.parent.push_back(token());
        c.nodes[0] = c.parent.back();
        for (int i = 1; i < 7; ++i) c.nodes[i] = token();
        std::string extra;
        if (row >> extra) throw std::runtime_error("unexpected extra token");
        for (int i : {1, 4}) {
            if (c.nodes[i] == c.nodes[i+1] || c.nodes[i] == c.nodes[i+2] || c.nodes[i+1] == c.nodes[i+2])
                throw std::runtime_error("duplicate sibling candidate");
        }
        cases.push_back(std::move(c));
    }
    if (!in.eof() || cases.empty()) throw std::runtime_error("missing or incomplete case input");
    return cases;
}

struct Node { int index; int depth; std::vector<int> sequences; };
std::vector<Node> make_tree(int width) {
    const int firsts = width == 3 ? 1 : 3;
    const int seconds = width == 7 ? 3 : 1;
    const int leaves = firsts - 1 + seconds;
    std::vector<int> all(leaves), main(seconds);
    std::iota(all.begin(), all.end(), 0);
    std::iota(main.begin(), main.end(), 0);
    std::vector<Node> tree{{0, 0, all}, {1, 1, main}};
    for (int i = 1; i < firsts; ++i) tree.push_back({1+i, 1, {seconds+i-1}});
    for (int i = 0; i < seconds; ++i) tree.push_back({4+i, 2, {i}});
    return tree;
}

struct Path { int depth, first, second, bonus; };
Path select_path(const NodeTokens & candidates, const NodeTokens & top, int width) {
    const int firsts = width == 3 ? 1 : 3;
    const int seconds = width == 7 ? 3 : 1;
    for (int i = 0; i < firsts; ++i) {
        if (candidates[1+i] != top[0]) continue;
        if (i == 0) for (int j = 0; j < seconds; ++j) {
            if (candidates[4+j] == top[1]) return {2, 0, j, top[4+j]};
        }
        return {1, i, -1, top[1+i]};
    }
    return {0, -1, -1, top[0]};
}

struct Commit {
    std::array<int, 3> ids{-1, -1, -1};
    int count = 0;
};

// Read the verification rows along the winning branch only, including its bonus.
template<class Next> Commit follow_width_seven(const NodeTokens & candidates, Next next) {
    Commit output;
    int node = 0;
    for (int depth = 0; depth < 3; ++depth) {
        const int id = next(node, depth);
        output.ids[output.count++] = id;
        if (node != 0 && node != 1) break;
        const auto begin = candidates.begin() + (node == 0 ? 1 : 4);
        const auto it = std::find(begin, begin + 3, id);
        if (it == begin + 3) break;
        node = int(it - candidates.begin());
    }
    return output;
}

int guard_top(const float * logits, int vocab, double * min_margin) {
    if (!logits) throw std::runtime_error("missing CPU logits");
    const float * end = logits + vocab;
    const float * winner = std::max_element(logits, end);
    if (!std::isfinite(*winner)) throw std::runtime_error("nonfinite winning logit");
    if (min_margin) {
        float second = -std::numeric_limits<float>::infinity();
        if (winner != logits) second = *std::max_element(logits, winner);
        if (winner + 1 != end) second = std::max(second, *std::max_element(winner + 1, end));
        if (!std::isfinite(second)) throw std::runtime_error("nonfinite runner-up");
        *min_margin = std::min(*min_margin, double(*winner) - second);
    }
    return int(winner - logits);
}

int wmain(int argc, wchar_t ** argv) try {
    const bool gpu_argmax = argc == 6 && std::wstring(argv[5]) == L"--gpu-argmax";
    const bool guard_pair = argc == 7 && std::wstring(argv[5]) == L"--guard-margin";
    if (argc != 5 && !gpu_argmax && !guard_pair)
        throw std::runtime_error("Usage: probe_gguf_branches <b13077 CUDA directory> <model.gguf> <cases.txt> <new.csv> [--gpu-argmax | --guard-margin THRESHOLD]");
    double threshold = 0;
    if (guard_pair) {
        wchar_t * end = nullptr;
        errno = 0;
        threshold = std::wcstod(argv[6], &end);
        if (end == argv[6] || *end != L'\0' || errno == ERANGE || !std::isfinite(threshold) || threshold < 0)
            throw std::runtime_error("--guard-margin requires a finite, nonnegative threshold");
    }
    const auto cases = read_cases(argv[3]);
    const fs::path dir = fs::absolute(argv[1]);
    const fs::path model_path = argv[2], output_path = argv[4];
    if (!fs::is_regular_file(model_path)) throw std::runtime_error("model file missing");
    if (fs::exists(output_path)) throw std::runtime_error("output already exists; choose a new CSV");
    const DWORD search = LOAD_LIBRARY_SEARCH_USER_DIRS | LOAD_LIBRARY_SEARCH_SYSTEM32;
    if (!SetDefaultDllDirectories(search) || !AddDllDirectory(dir.c_str()))
        throw std::runtime_error("could not set process DLL directory");
    if (_putenv_s("GGML_BACKEND_PATH", "") != 0) throw std::runtime_error("could not clear external backend override");
    auto load = [&](const wchar_t * dll) {
        return LoadLibraryExW((dir / dll).c_str(), nullptr, search | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    };
    auto base = load(L"ggml-base.dll");
    auto ggml = load(L"ggml.dll");
    auto llama = load(L"llama.dll");
    if (!base || !ggml || !llama) throw std::runtime_error("could not load b13077 runtime DLLs");
    symbol<decltype(&ggml_backend_load_all_from_path)>(ggml, "ggml_backend_load_all_from_path")(dir.u8string().c_str());
    auto cuda = symbol<decltype(&ggml_backend_reg_by_name)>(ggml, "ggml_backend_reg_by_name")("CUDA");
    if (!cuda || !symbol<decltype(&ggml_backend_reg_dev_count)>(base, "ggml_backend_reg_dev_count")(cuda))
        throw std::runtime_error("no CUDA device in the specified runtime");
    ggml_backend_dev_t devices[] = {
        symbol<decltype(&ggml_backend_reg_dev_get)>(base, "ggml_backend_reg_dev_get")(cuda, 0), nullptr
    };
#define FN(n) auto n = symbol<decltype(&::n)>(llama, #n)
    FN(llama_backend_init); FN(llama_backend_free); FN(llama_model_default_params);
    FN(llama_context_default_params); FN(llama_model_load_from_file); FN(llama_init_from_model);
    FN(llama_model_get_vocab); FN(llama_vocab_n_tokens); FN(llama_batch_init); FN(llama_batch_free);
    FN(llama_get_memory); FN(llama_memory_clear); FN(llama_memory_seq_cp); FN(llama_memory_seq_rm);
    FN(llama_memory_seq_pos_max); FN(llama_decode); FN(llama_synchronize); FN(llama_get_logits_ith);
    FN(llama_free); FN(llama_model_free);
    FN(llama_sampler_chain_default_params); FN(llama_sampler_chain_init); FN(llama_sampler_chain_add);
    FN(llama_sampler_init_greedy); FN(llama_sampler_init); FN(llama_sampler_free);
    FN(llama_get_sampled_token_ith); FN(llama_get_sampled_logits_count_ith);
    FN(llama_get_sampled_probs_count_ith); FN(llama_get_sampled_candidates_count_ith);

    // The CRT's exclusive-create mode also protects a file created after the existence check.
    std::FILE * file = nullptr;
    if (_wfopen_s(&file, output_path.c_str(), L"wx") != 0) throw std::runtime_error("could not create a new CSV");
    std::unique_ptr<std::FILE, decltype(&std::fclose)> csv(file, &std::fclose);
    std::ostringstream out;
    if (guard_pair) {
        out << "case_id,round,parent_tokens,mode,order,flag,scalar_steps,packed_steps,min_margin,"
               "packed0,packed1,packed2,output0,output1,output2,output_count,full_ms,after_setup_ms,retry_ms\n"
            << std::setprecision(17);
    } else {
        out << "case_id,round,parent_tokens,width,rep,sync_ms,with_argmax_ms,committed,first_rank,second_rank,bonus_id,"
               "oracle_committed,oracle_bonus_id,matched_nodes";
        for (int i = 0; i < 7; ++i) out << ",observed_" << i << ",oracle_" << i;
        out << '\n' << std::fixed << std::setprecision(6);
    }
    auto write_case = [&] {
        const auto chunk = out.str();
        if (std::fwrite(chunk.data(), 1, chunk.size(), csv.get()) != chunk.size() || std::fflush(csv.get()) != 0)
            throw std::runtime_error("result write failed");
        out.str("");
    };

    llama_backend_init();
    OnExit backend_cleanup{llama_backend_free};
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 999; mp.devices = devices;
    auto model = llama_model_load_from_file(model_path.u8string().c_str(), mp);
    if (!model) throw std::runtime_error("model load failed");
    OnExit model_cleanup{[&] { llama_model_free(model); }};
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab != 262144) throw std::runtime_error("unexpected vocabulary");
    auto cp = llama_context_default_params();
    size_t max_parent = 0;
    for (const auto & c : cases) max_parent = std::max(max_parent, c.parent.size());
    cp.n_ctx = int(std::max<size_t>(512, (max_parent - 1 + 7 + 255)/256*256));
    cp.n_batch = 256; cp.n_ubatch = 64; cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_unified = true; cp.n_seq_max = 1;
    auto scalar = guard_pair ? nullptr : llama_init_from_model(model, cp);
    if (!guard_pair && !scalar) throw std::runtime_error("could not create scalar context");
    OnExit scalar_cleanup{[&] { if (scalar) llama_free(scalar); }};
    cp.n_seq_max = 5;
    auto trim = id_only_interface();
    std::vector<std::unique_ptr<llama_sampler, decltype(llama_sampler_free)>> chains;
    std::array<llama_sampler_seq_config, 5> configs{};
    if (gpu_argmax) {
        cp.n_outputs_max = 7;
        cp.n_outputs_max_per_seq = 3;  // shared root, first choice and second choice
        chains.reserve(configs.size());
        for (size_t s = 0; s < configs.size(); ++s) {
            auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            if (!chain) throw std::runtime_error("could not create sampler chain");
            chains.emplace_back(chain, llama_sampler_free);
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
            llama_sampler_chain_add(chain, llama_sampler_init(&trim, nullptr));
            configs[s] = {static_cast<llama_seq_id>(s), chain};
        }
        cp.samplers = configs.data();
        cp.n_samplers = configs.size();
    }
    auto packed = llama_init_from_model(model, cp);
    if (!packed) throw std::runtime_error("could not create packed context");
    OnExit packed_cleanup{[&] { llama_free(packed); }};
    auto batch = llama_batch_init(256, 0, 5);
    OnExit batch_cleanup{[&] { llama_batch_free(batch); }};
    auto row = [&](int i, llama_token t, int pos, const std::vector<int> & seqs, bool output) {
        batch.token[i] = t; batch.pos[i] = pos; batch.n_seq_id[i] = int(seqs.size());
        std::copy(seqs.begin(), seqs.end(), batch.seq_id[i]); batch.logits[i] = output;
    };
    auto decode = [&](llama_context * ctx) {
        auto rc = llama_decode(ctx, batch);
        if (rc) throw std::runtime_error("decode failed: " + std::to_string(rc));
        llama_synchronize(ctx);
    };
    auto argmax = [&](llama_context * ctx, int i) {
        auto logits = llama_get_logits_ith(ctx, i);
        if (!logits) throw std::runtime_error("missing logits");
        return int(std::max_element(logits, logits+vocab)-logits);
    };
    int calls = 0, diffs = 0;
    const std::array<int, 3> widths{3, 5, 7};
    const auto guard_tree = guard_pair ? make_tree(7) : std::vector<Node>{};
    std::array<int, 7> output_row{};
    for (int i = 0; i < int(guard_tree.size()); ++i) output_row[guard_tree[i].index] = i;
    const std::vector<int> seq0{0};
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto & c = cases[ci];
        const int pos = int(c.parent.size()) - 1;  // root token has NOT entered the KV
        for (auto ctx : {scalar, packed}) {
            if (!ctx) continue;
            auto mem = llama_get_memory(ctx);
            llama_memory_clear(mem, false);
            for (int i = 0; i < pos; i += 256) {
                batch.n_tokens = std::min(256, pos-i);
                for (int j = 0; j < batch.n_tokens; ++j) row(j, c.parent[i+j], i+j, {0}, j == batch.n_tokens-1);
                decode(ctx);
            }
            if (ctx == packed) for (int s = 1; s < 5; ++s) llama_memory_seq_cp(mem, 0, s, 0, pos);
        }
        auto restore = [&](llama_context * ctx, int count) {
            auto mem = llama_get_memory(ctx);
            for (int s = 0; s < count; ++s)
                if (!llama_memory_seq_rm(mem, s, pos, -1) || llama_memory_seq_pos_max(mem, s) != pos-1)
                    throw std::runtime_error("KV prefix restore failed");
        };
        auto prepare_tree = [&](const std::vector<Node> & tree) {
            batch.n_tokens = int(tree.size());
            for (int i = 0; i < batch.n_tokens; ++i)
                row(i, c.nodes[tree[i].index], pos+tree[i].depth, tree[i].sequences, true);
        };
        if (guard_pair) {
            auto ms = [](auto start, auto end) { return std::chrono::duration<double, std::milli>(end-start).count(); };
            for (int order = 0; order < 2; ++order) {
                const bool guard = (ci + order) % 2 != 0;
                const auto start = Clock::now();
                restore(packed, 5);
                prepare_tree(guard_tree);
                const auto ready = Clock::now();
                decode(packed);
                double margin = std::numeric_limits<double>::infinity();
                const auto fast = follow_width_seven(c.nodes, [&](int node, int) {
                    return guard_top(llama_get_logits_ith(packed, output_row[node]), vocab, guard ? &margin : nullptr);
                });
                const bool retry = guard && margin <= threshold;
                Commit output = fast;
                const auto checked = Clock::now();
                if (retry) {
                    restore(packed, 5);
                    output = follow_width_seven(c.nodes, [&](int node, int depth) {
                        batch.n_tokens = 1;
                        row(0, c.nodes[node], pos+depth, seq0, true);
                        decode(packed);
                        return guard_top(llama_get_logits_ith(packed, 0), vocab, nullptr);
                    });
                }
                const auto done = Clock::now();
                out << c.id << ',' << c.round << ',' << c.parent.size() << ',' << (guard ? "guard" : "plain")
                    << ',' << order << ',' << retry << ',' << (retry ? output.count : 0) << ',' << fast.count << ',';
                if (guard) out << margin;
                for (int id : fast.ids) out << ',' << id;
                for (int id : output.ids) out << ',' << id;
                out << ',' << output.count << ',' << ms(start, done) << ',' << ms(ready, done)
                    << ',' << (retry ? ms(checked, done) : 0.0) << '\n';
            }
            write_case();
            continue;
        }
        NodeTokens oracle{};
        for (int i = 0; i < 7; ++i) {
            restore(scalar, 1);
            std::vector<int> path{0};
            if (i >= 4) path.push_back(1);
            if (i > 0) path.push_back(i);
            batch.n_tokens = 1;
            for (size_t j = 0; j < path.size(); ++j) {
                row(0, c.nodes[path[j]], pos + int(j), {0}, true);
                decode(scalar);
            }
            oracle[i] = argmax(scalar, 0);
        }
        for (int k = 0; k < 3; ++k) {
            const int width = widths[(ci+k)%3];
            const auto tree = make_tree(width);
            const auto reference = select_path(c.nodes, oracle, width);
            for (int rep = -2; rep < 6; ++rep) {
                restore(packed, 5);
                prepare_tree(tree);
                const auto start = Clock::now();
                decode(packed);
                const auto synced = Clock::now();
                NodeTokens top; top.fill(-1);
                for (int i = 0; i < width; ++i) {
                    top[tree[i].index] = gpu_argmax ? llama_get_sampled_token_ith(packed, i) : argmax(packed, i);
                }
                const auto end = Clock::now();
                if (gpu_argmax) {
                    for (int i = 0; i < width; ++i) {
                        const auto id = top[tree[i].index];
                        if (id < 0 || id >= vocab || llama_get_sampled_logits_count_ith(packed, i) != 0 ||
                            llama_get_sampled_probs_count_ith(packed, i) != 0 ||
                            llama_get_sampled_candidates_count_ith(packed, i) != 0)
                            throw std::runtime_error("expected one GPU token ID and no vocabulary arrays at packed row " +
                                                     std::to_string(i));
                    }
                }
                if (rep < 0) continue;
                int matches = 0;
                for (const auto & n : tree) matches += top[n.index] == oracle[n.index];
                const auto winner = select_path(c.nodes, top, width);
                out << c.id << ',' << c.round << ',' << c.parent.size() << ',' << width << ',' << rep
                    << ',' << std::chrono::duration<double, std::milli>(synced-start).count()
                    << ',' << std::chrono::duration<double, std::milli>(end-start).count()
                    << ',' << 1+winner.depth << ',' << winner.first << ',' << winner.second << ',' << winner.bonus
                    << ',' << 1+reference.depth << ',' << reference.bonus << ',' << matches;
                for (int i = 0; i < 7; ++i) out << ',' << top[i] << ',' << oracle[i];
                out << '\n';
                ++calls; diffs += width - matches;
            }
        }
        write_case();
    }
    if (guard_pair) std::cout << cases.size() << " states, two modes\n";
    else std::cout << calls << " timed calls, " << diffs << " node argmax differences ("
                   << (gpu_argmax ? "GPU" : "CPU") << " packed argmax)\n";
    return 0;
} catch (const std::exception & ex) { std::cerr << ex.what() << '\n'; return 1; }
