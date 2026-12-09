// Pixel proposals are verified by b13077 Huihui target logits. Windows x64, C++17.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "llama.h"
#include <windows.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

template<class T> T symbol(HMODULE module, const char * name) {
    auto ptr = GetProcAddress(module, name);
    if (!ptr) throw std::runtime_error(std::string("missing export ") + name);
    return reinterpret_cast<T>(ptr);
}

template<class F> struct OnExit { F action; ~OnExit() { action(); } };
template<class F> OnExit(F) -> OnExit<F>;

int wmain(int argc, wchar_t **argv) try {
    if(argc!=4) throw std::runtime_error("Usage: live-target <b13077-CUDA-dir> <Huihui.gguf> <q4_0|q8_0>");
    const fs::path dir=fs::absolute(argv[1]), model_path=argv[2];
    std::wstring kv=argv[3];
    if(kv!=L"q4_0" && kv!=L"q8_0") throw std::runtime_error("unknown KV type");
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
    FN(llama_get_memory); FN(llama_memory_clear); FN(llama_memory_seq_rm);
    FN(llama_memory_seq_pos_max); FN(llama_decode); FN(llama_synchronize); FN(llama_get_logits_ith);
    FN(llama_free); FN(llama_model_free);
    FN(llama_tokenize); FN(llama_token_to_piece); FN(llama_vocab_is_eog); FN(llama_n_ctx);
    llama_backend_init();
    OnExit backend_cleanup{llama_backend_free};
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 999; mp.devices = devices;
    auto model = llama_model_load_from_file(model_path.u8string().c_str(), mp);
    if (!model) throw std::runtime_error("model load failed");
    OnExit model_cleanup{[&] { llama_model_free(model); }};
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab != 262144) throw std::runtime_error("unexpected vocabulary");
    const auto * vocabulary=llama_model_get_vocab(model);
    auto cp=llama_context_default_params();
    cp.n_ctx=131072; cp.n_seq_max=1; cp.kv_unified=true; cp.n_batch=1024; cp.n_ubatch=256;
    cp.n_threads=8; cp.n_threads_batch=8; cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=kv==L"q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx || llama_n_ctx(ctx)!=131072) throw std::runtime_error("target context=131072 unavailable");
    OnExit ctx_cleanup{[&]{llama_free(ctx);}};
    auto batch=llama_batch_init(1024,0,1);
    OnExit batch_cleanup{[&]{llama_batch_free(batch);}};
    const auto mem=llama_get_memory(ctx);
    auto decode=[&](const int *tokens,int count,int position,bool outputs) {
        batch.n_tokens=count;
        for(int i=0;i<count;++i) {
            batch.token[i]=tokens[i]; batch.pos[i]=position+i;
            batch.n_seq_id[i]=1; batch.seq_id[i][0]=0; batch.logits[i]=outputs;
        }
        if(llama_decode(ctx,batch)!=0) throw std::runtime_error("target decode failed");
        llama_synchronize(ctx);
    };
    auto winner=[&](int i) {
        auto *scores=llama_get_logits_ith(ctx,i);
        if(!scores) throw std::runtime_error("missing target logits");
        return int(std::max_element(scores,scores+vocab)-scores);
    };
    auto piece=[&](int t) {
        std::string bytes(128,'\0');
        int n=llama_token_to_piece(vocabulary,t,bytes.data(),int(bytes.size()),0,false);
        if(n<0) {bytes.resize(-n); n=llama_token_to_piece(vocabulary,t,bytes.data(),int(bytes.size()),0,false);}
        if(n<0) throw std::runtime_error("could not decode token piece");
        static const char hex[]="0123456789abcdef";
        std::string out;
        for(int j=0;j<n;++j) {unsigned char c=bytes[j];out+=hex[c>>4];out+=hex[c&15];}
        return out;
    };
    auto trim=[&](int pos) {
        if(!llama_memory_seq_rm(mem,0,pos,-1) || llama_memory_seq_pos_max(mem,0)!=pos-1)
            throw std::runtime_error("could not restore KV prefix");
    };
    auto read_ids=[&](std::istringstream &in,size_t limit) {
        std::vector<int> ids; int id;
        while(in>>id) {
            if(id<0 || id>=vocab || ids.size()>=limit) throw std::runtime_error("invalid token input");
            ids.push_back(id);
        }
        if(!in.eof()) throw std::runtime_error("malformed token input");
        return ids;
    };
    std::cout<<"READY 131072\n"<<std::flush;
    int pos=0,anchor=-1,remaining=0;
    std::string line;
    while(std::getline(std::cin,line)) {
        std::istringstream in(line); std::string op; in>>op;
        if(op=="QUIT") break;
        if(op=="TOK" || op=="CAND") {
            int add,special; std::string hex,raw;
            if(!(in>>add>>special)) throw std::runtime_error("malformed tokenization request");
            in>>hex;
            if(hex.size()%2 || hex.size()>16*1024*1024) throw std::runtime_error("invalid encoded text");
            for(size_t i=0;i<hex.size();i+=2) raw+=static_cast<char>(std::stoi(hex.substr(i,2),nullptr,16));
            std::vector<int> ids(raw.size()+16);
            int n=llama_tokenize(vocabulary,raw.data(),int(raw.size()),ids.data(),int(ids.size()),add!=0,special!=0);
            if(n<0) throw std::runtime_error("tokenization failed");
            std::cout<<"TOK";
            for(int i=0;i<n;++i) {
                std::cout<<' '<<ids[i];
                if(op=="CAND") std::cout<<'@'<<piece(ids[i]);
            }
            std::cout<<'\n'<<std::flush;
            continue;
        }
        if(op=="BEGIN") {
            if(!(in>>remaining) || remaining<1) throw std::runtime_error("invalid output limit");
            auto ids=read_ids(in,131072);
            if(ids.empty() || ids.size()+static_cast<size_t>(remaining)>131072)
                throw std::runtime_error("input and output reservation exceed context");
            llama_memory_clear(mem,false); pos=int(ids.size())-1; anchor=ids.back();
            for(int i=0;i<pos;i+=1024) decode(ids.data()+i,std::min(1024,pos-i),i,false);
            std::cout<<"BEGUN "<<ids.size()<<'\n'<<std::flush;
            continue;
        }
        int strict=0;
        if(op!="STEP" || !(in>>strict) || anchor<0 || remaining<=0)
            throw std::runtime_error("invalid decode request");
        auto draft=read_ids(in,16);
        draft.resize(std::min(draft.size(),static_cast<size_t>(remaining-1)));
        for(int token:draft) if(llama_vocab_is_eog(vocabulary,token)) throw std::runtime_error("special draft");
        std::vector<int> staged{anchor}; staged.insert(staged.end(),draft.begin(),draft.end());
        decode(staged.data(),int(staged.size()),pos,true);
        auto select=[&](auto predict) {
            std::vector<int> result;
            for(size_t i=0;i<staged.size();++i) {
                int token=predict(int(i)); result.push_back(token);
                if(llama_vocab_is_eog(vocabulary,token) || i>=draft.size() || token!=draft[i]) break;
            }
            return result;
        };
        auto packed=select(winner);
        auto result=packed;
        if(strict && !draft.empty()) {
            trim(pos);
            result=select([&](int idx) {decode(&staged[idx],1,pos+idx,true); return winner(0);});
        } else if(result.size()<staged.size()) trim(pos+int(result.size()));
        // Input rows kept: [old anchor, accepted candidates]. The newly chosen last ID is pending.
        pos+=int(result.size()); anchor=result.back(); remaining-=int(result.size());
        bool eos=llama_vocab_is_eog(vocabulary,anchor);
        if(eos) remaining=0;
        std::cout<<"IDS "<<draft.size()<<' '<<result.size()-1<<' '<<eos<<' '<<(packed!=result)<<' '<<pos;
        for(int token:result) std::cout<<' '<<token<<'@'<<piece(token);
        std::cout<<'\n'<<std::flush;
    }
    return 0;
} catch(const std::exception &e) {std::cerr<<"live-target: "<<e.what()<<'\n';return 1;}
