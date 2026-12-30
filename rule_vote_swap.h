// Called from the same per-layer GPU probe that produced the original responses.
// Replace the residual addition at the final position. Keep the recipient prefix.
using Hidden = std::array<float,dim>;
struct Exchange {
    int recipient = -1, donor = -1, site = -1, end = -1;
    bool seen = false;
    std::string name;
    std::ifstream states;
    void begin() {
        check(bool(std::cin >> recipient >> donor >> site), "Missing exchange");
        check(recipient>=0 && recipient<432 && donor>=0 && donor<432 &&
              (site==-1 || (site>0 && site<52) || site==99 || site==95 || site==77), "Bad exchange");
        end=site>=52 ? site-52 : site;
        name = site<0 ? "" : std::string(end%2?"l_out-":"ffn_inp-")+std::to_string(end/2);
        seen=false;
    }
    Hidden original(int prompt,int block) {
        constexpr size_t stride = 53*sizeof(Hidden)+4*sizeof(float);
        Hidden result;
        check(block>=0 && block<52 && states.seekg(prompt*stride+block*sizeof(Hidden)) &&
              states.read(reinterpret_cast<char *>(result.data()),sizeof(result)), "Missing donor");
        return result;
    }
    void apply(ggml_tensor *t) {
        check(!seen && site>0 && t->type==GGML_TYPE_F32 &&
              t->ne[0]==dim && ggml_is_contiguous(t), "Bad swap position");
        Hidden current;
        auto offset=(ggml_nelements(t)-dim)*sizeof(float);
        ggml_backend_tensor_get(t,current.data(),offset,sizeof(current));
        check(current==original(recipient,end),"Unexpected recipient");
        int before=end-(site>=52 ? 4 : 1);
        auto from=original(donor,before), to=original(donor,end), prior=original(recipient,before);
        if(recipient!=donor) {
            for(int i=0;i<dim;++i) current[i]=float(double(prior[i])+(double(to[i])-from[i]));
        }
        ggml_backend_tensor_set(t,current.data(),offset,sizeof(current));
        seen=true;
    }
};
