// Preserve a measured activation subspace using legal Q3_K codes. The matched
// control takes each step at another coordinate with exactly the same scale.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

constexpr int dim = 3072, vocab = 131072, rank_n = 16;
using Codes = std::array<uint8_t, 1320>;
using Vector = std::array<float, dim>;
using Projection = std::array<float, rank_n>;

static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

static size_t locate(const char *path, ggml_type kind) {
    auto *meta = gguf_init_from_file(path, {true, nullptr});
    check(meta && gguf_find_tensor(meta, "output.weight") < 0, "Expected tied head");
    int64_t index = gguf_find_tensor(meta, "token_embd.weight");
    check(index >= 0 && gguf_get_tensor_type(meta, index) == kind &&
          gguf_get_tensor_size(meta, index) == vocab*ggml_row_size(kind, dim), "Wrong token matrix");
    size_t offset = gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta, index);
    gguf_free(meta);
    return offset;
}

static int code(const Codes &raw, int j) {
    const auto *b = raw.data() + j/256*110;
    int low = (b[32+(j/128%2)*32+j%32] >> (2*(j/32%4))) & 3;
    return low - ((b[j%32] & (1 << (j/32%8))) ? 0 : 4);
}

static void change(Codes &raw, int j, int step) {
    auto *b = raw.data() + j/256*110;
    int value = code(raw, j)+step;
    int shift = 2*(j/32%4);
    auto &low = b[32+(j/128%2)*32+j%32];
    low = (low & ~(3 << shift)) | (((value+4)&3) << shift);
    uint8_t bit = 1 << (j/32%8);
    if (value >= 0) b[j%32] |= bit;
    else b[j%32] &= ~bit;
    check(code(raw, j) == value, "Bad code change");
}

static float dot(const Projection &a, const Projection &b) {
    float sum = 0;
    for (int j=0;j<rank_n;++j) sum += a[j]*b[j];
    return sum;
}

int main(int argc, char **argv) try {
    check(argc == 7, "Expected source, compressed model, directions, two outputs, seed");
    ggml_cpu_init();
    auto decode6 = ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
    auto decode3 = ggml_get_type_traits(GGML_TYPE_Q3_K)->to_float;
    std::ifstream wide(argv[1],std::ios::binary), narrow(argv[2],std::ios::binary), basis(argv[3],std::ios::binary);
    std::ofstream guided(argv[4],std::ios::binary|std::ios::trunc), other(argv[5],std::ios::binary|std::ios::trunc);
    std::mt19937 rng(std::stoul(argv[6]));
    wide.seekg(locate(argv[1], GGML_TYPE_Q6_K));
    narrow.seekg(locate(argv[2], GGML_TYPE_Q3_K));
    std::array<Projection, dim> x;
    check(basis.read(reinterpret_cast<char *>(x.data()),sizeof(x)) && basis.peek()==EOF,"Wrong basis");
    Vector diagonal;
    double trace=0;
    for (int j=0;j<dim;++j) trace += diagonal[j]=dot(x[j],x[j]);
    check(trace>0 && std::isfinite(trace),"Invalid directions");
    for (auto &e:diagonal) e += float(2*trace/dim);

    double norm[3]={}, distortion[3]={}, distance[3]={};
    int changed=0, rows=0;
    for (int token=0;token<vocab;++token) {
        std::array<uint8_t,2520> original;
        Codes raw;
        check(wide.read(reinterpret_cast<char *>(original.data()),original.size()) &&
              narrow.read(reinterpret_cast<char *>(raw.data()),raw.size()),"Truncated row");
        Codes unit=raw, edit=raw, sham=raw;
        for (int j=0;j<dim/256;++j) {
            auto *b=unit.data()+110*j;
            std::fill(b,b+32,255);
            std::fill(b+32,b+96,0x55);
        }
        Vector source,base,step;
        decode6(original.data(),source.data(),dim);
        decode3(raw.data(),base.data(),dim);
        decode3(unit.data(),step.data(),dim);
        Projection residual{};
        for (int j=0;j<dim;++j) {
            check(step[j]*code(raw,j)==base[j],"Invalid scale or code");
            for (int r=0;r<rank_n;++r) residual[r]+=(base[j]-source[j])*x[j][r];
        }
        float initial=dot(residual,residual);
        int edits=0;
        for (int group=0;group<dim;group+=128) {
            float best=0;
            int selected=-1, direction=0;
            for (int j=group;j<group+128;++j) {
                float grad=step[j]*dot(x[j],residual);
                int move=grad>0 ? -1 : 1;
                int target=code(raw,j)+move;
                float gain=2*std::abs(grad)-step[j]*step[j]*diagonal[j];
                if (gain>best && target>=-4 && target<=3) {
                    best=gain; selected=j; direction=move;
                }
            }
            if (selected<0) continue;
            int first=(rng()%15)+1, alternate=-1;
            for (int z=0;z<15;++z) {
                int offset=(first-1+z)%15+1;
                int j=selected/16*16+(selected+offset)%16;
                int target=code(raw,j)+direction;
                if (target>=-4 && target<=3) { alternate=j; break; }
            }
            if (alternate<0) continue;
            check(alternate!=selected && step[selected]==step[alternate],"Unmatched perturbation");
            change(edit,selected,direction);
            change(sham,alternate,direction);
            for (int r=0;r<rank_n;++r) residual[r]+=direction*step[selected]*x[selected][r];
            ++edits;
        }
        int index=0;
        for (auto *packed:{&raw,&edit,&sham}) {
            Vector now;
            decode3(packed->data(),now.data(),dim);
            Projection delta{};
            double movement=0;
            int count=0;
            for (int j=0;j<dim;++j) {
                double diff=now[j]-base[j];
                if (diff!=0) ++count;
                movement+=diff*diff;
                double err=now[j]-source[j];
                distortion[index]+=err*err;
                for (int r=0;r<rank_n;++r) delta[r]+=float(err)*x[j][r];
            }
            distance[index]+=movement;
            norm[index]+=dot(delta,delta);
            check(count==(index ? edits : 0),"Unintended changes");
            if (index==1) check(dot(delta,delta)<=initial*1.0001f+1.e-8f,"Worse reconstruction");
            ++index;
        }
        changed+=edits; rows+=(edits>0);
        guided.write(reinterpret_cast<const char *>(edit.data()),edit.size());
        other.write(reinterpret_cast<const char *>(sham.data()),sham.size());
    }
    guided.close(); other.close();
    check(guided && other && std::abs(distance[1]-distance[2])<1e-8*distance[1],"Mismatched edit");
    std::cout.precision(14);
    std::cout << rows << " " << changed << "\n";
    for (int i=0;i<3;++i) std::cout << norm[i] << ' ' << distortion[i] << ' ' << distance[i] << "\n";
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
