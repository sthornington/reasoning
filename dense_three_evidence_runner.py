"""Replace three opening rows with two residual projections on the first token."""

from pathlib import Path

import dense_action_parent as modules
import dense_three_operation_time as parent

SCRIPT = Path(__file__)
ROOT = parent.ROOT / "residual"
LOGIC, TOOLS = KINDS = parent.KINDS
backend = modules.isolated(parent.parent.base.base)
backend.ROOT, backend.SCRIPT = ROOT, SCRIPT
native = backend.native


def program(kind):
    src = parent.program(kind)
    for before, after in (
        ("    std::array<std::array<float,8448>,3> later{};", ""),
        (
            """        if(timing==5) {
            f.read(reinterpret_cast<char*>(later.data()),sizeof(later));
            for(const auto &row:later) for(float x:row) check(std::isfinite(x),"Bad later row");
        }""",
            "",
        ),
        (
            "    int timing=4;",
            """    int timing=6;
    struct Evidence {
        int layer=-1;
        std::array<float,width+1> w{};
        double score=0;
        void observe(ggml_tensor *t) {
            auto n=ggml_nelements(t);
            check(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                  t->ne[0]==width && n>=width && n%width==0,"Invalid evidence input");
            std::array<float,width> x;
            ggml_backend_tensor_get(t,x.data(),(n-width)*sizeof(float),sizeof(x));
            double norm=0,dot=0;
            for(int i=0;i<width;i++) {
                norm+=double(x[i])*x[i];
                dot+=double(x[i])*w[i];
            }
            score=dot/std::sqrt(norm)+w[width];
            check(norm>0 && std::isfinite(score),"Invalid evidence coordinate");
        }
    };
    Evidence card, date;
    int evidence_seen=0;""",
        ),
        ("timing>=4 && timing<=6", "timing>=6 && timing<=9"),
        (
            "        f.read(reinterpret_cast<char*>(queries.data()),sizeof(queries));",
            """        for(int j=0;j<25;++j) {
            if(timing==7 && j<3) queries[j].fill(0);
            else f.read(reinterpret_cast<char*>(queries[j].data()),sizeof(queries[j]));
        }""",
        ),
        (
            '        check(f && f.peek()==EOF,"Incomplete projection");',
            """        if(timing==7) {
            f.read(reinterpret_cast<char*>(&card.layer),sizeof(int));
            f.read(reinterpret_cast<char*>(&date.layer),sizeof(int));
            check(card.layer==11 && date.layer==13,"Unregistered evidence sites");
            for(auto entry:{&card,&date}) {
                f.read(reinterpret_cast<char*>(entry->w.data()),sizeof(entry->w));
                for(float v:entry->w) check(std::isfinite(v),"Invalid residual weights");
            }
        }
        check(f && f.peek()==EOF,"Incomplete projection");""",
        ),
        (
            """            if(K==25 && !initial && j<3) {
                if(timing==5) row=later[j].data();
                if(timing==6) {result[j]=0; continue;}
            }""",
            """            if(K==25 && j<3 && (!initial || timing==7)) {
                result[j]=0; continue;
            }""",
        ),
        (
            """            int begin=(!initial && timing==6) ? 3 : 0;
            int winner=std::max_element(decision.begin()+begin,decision.begin()+23)-decision.begin();
            slot=decision[winner]>=threshold ? winner : -1;""",
            """            if(initial && timing==7) {
                check(evidence_seen==3,"Missing evidence");
                evidence_seen=0;
                slot=card.score<=0 ? 0 : (date.score<=0 ? 1 : 2);
            } else {
                int begin=initial ? 0 : 3;
                int end=initial && timing==9 ? 3 : 23;
                int winner=std::max_element(decision.begin()+begin,decision.begin()+end)-decision.begin();
                slot=((initial && timing>=8) || decision[winner]>=threshold) ? winner : -1;
            }""",
        ),
        (
            """    if(ask) return read || write || address || query || norm || gate || up;""",
            """    const bool card=!std::strcmp(t->name,"l_out-11");
    const bool date=!std::strcmp(t->name,"l_out-13");
    if(ask) return card || date || read || write || address || query || norm || gate || up;
    if(card || date) {
        if(head.timing==7 && head.initial) {
            check(head.evidence_seen==(card ? 0 : 1),"Wrong residual order");
            (card ? head.card : head.date).observe(t);
            head.evidence_seen|=card ? 1 : 2;
        }
        return true;
    }""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Unrecognized decoder source")
        src = src.replace(before, after)
    return src


backend.program = program


def job():
    from campaign import Work

    return Work(
        "evidence-reader-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(parent.native(k).BUILD for k in KINDS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for k in KINDS:
            z = native(k)
            z.build()
            z.built()
            print("Verified evidence reader", k, flush=True)
