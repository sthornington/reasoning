"""Load the shortened tokenizer directly, with an independent byte round-trip audit."""

from pathlib import Path

import dense_three_lexicon as lex
from dense_action_parent import isolated

SCRIPT = Path(__file__)
t, n = lex.t, lex.n


def program(kind):
    code = t.program(kind)
    for old, new in [
        ("rows<=1440", "rows<=6000"),
        (
            "llama_vocab_n_tokens(v) == vocab",
            "(llama_vocab_n_tokens(v)==vocab || llama_vocab_n_tokens(v)==4096)",
        ),
        (
            "    auto cp = llama_context_default_params();",
            r"""
    if(mode=="lexicon") {
        check(!gpu,"Host audit only");
        for(int j=0;j<rows;++j) {
            int bytes;
            check(bool(std::cin>>bytes) && bytes>0 && bytes<=8192,"Bad input length");
            std::string prompt(bytes,' ');
            for(auto &c:prompt) {
                int byte;
                check(bool(std::cin>>byte) && byte>0 && byte<=255,"Invalid byte");
                c=char(byte);
            }
            std::vector<llama_token> ids(bytes+8);
            int num=llama_tokenize(v,prompt.data(),bytes,ids.data(),int(ids.size()),false,true);
            check(num>0 && num<=int(ids.size()),"No tokens");
            std::string decoded(bytes+8,' ');
            int got=llama_detokenize(v,ids.data(),num,decoded.data(),int(decoded.size()),false,true);
            check(got==bytes && decoded.substr(0,bytes)==prompt,"Different text after tokenization");
            for(int k=0;k<num;++k) {
                check(ids[k]>=0 && ids[k]<llama_vocab_n_tokens(v),"Token out of range");
                prefix<<ids[k]<<' ';
            }
            prefix<<'\n';
        }
        std::string more;
        check(!(std::cin>>more) && bool(prefix),"Audit count mismatch");
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    auto cp = llama_context_default_params();""",
        ),
    ]:
        if code.count(old) != 1:
            raise ValueError("Unexpected action runner")
        code = code.replace(old, new)
    return code


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = lex.ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)

if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        native.build()
        native.built()
