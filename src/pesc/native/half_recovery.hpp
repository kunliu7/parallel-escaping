// Four-lane Pauli frame keyed exclusively by the released word and terminal syndrome.
struct HalfAxis {
    struct Column {uint64_t syndrome; unsigned frame;};
    array<Column,72> columns{};
    unordered_map<uint64_t,unsigned> small;
    void read(istream& in) {
        for (auto& c: columns) in >> c.syndrome >> c.frame;
        small.emplace(0,0);
        for (auto a: columns) small.emplace(a.syndrome,a.frame);
        for (int a=0;a<72;a++) for (int b=0;b<a;b++)
            small.emplace(columns[a].syndrome^columns[b].syndrome,columns[a].frame^columns[b].frame);
        // For equivalent weight-three data witnesses use the first lexicographic loop witness.
        for (int a=0;a<72;a++) for (int b=0;b<a;b++) for (int c=0;c<b;c++)
            small.emplace(columns[a].syndrome^columns[b].syndrome^columns[c].syndrome,
                          columns[a].frame^columns[b].frame^columns[c].frame);
    }
    int find(uint64_t syndrome,int extra) const {
        auto known=small.find(syndrome);
        if (known!=small.end()) return known->second;
        if (!extra || popcount(syndrome)>3*(3+extra)) return -1;
        auto bit=uint64_t(1)<<countr_zero(syndrome);
        for (auto c: columns) if (c.syndrome&bit) {
            int child=find(syndrome^c.syndrome,extra-1);
            if (child>=0) return unsigned(child)^c.frame;
        }
        return -1;
    }
};

struct HalfRecovery {
    struct Action {unsigned logical; double weight;};
    struct Single {Word key; Action action;};
    vector<Single> singles;
    unordered_map<Word,vector<Action>,Hash> pairs;
    unordered_map<Word,unsigned,Hash> fixed,cache;
    unordered_map<uint64_t,unsigned> public_frame;
    HalfAxis z,x;
    explicit HalfRecovery(const string& dir) {
        ifstream in(dir+"/recovery.txt");
        size_t nf,ns,np,nw;
        if (!(in>>nf>>ns>>np>>nw)) throw runtime_error("missing Half-Gross recovery");
        fixed.reserve(2*nf);
        pairs.reserve(np);
        for (size_t i=0; i<nf+ns+np; ++i) {
            Word key{}; Action a{};
            in>>key[2]>>key[0]>>key[1]>>a.logical>>a.weight;
            if (i<nf) fixed.emplace(key,a.logical);
            else if (i<nf+ns) singles.push_back({key,a});
            else pairs[key].push_back(a);
        }
        for (size_t i=0;i<nw;i++) {
            uint64_t v;unsigned f;in>>v>>f;public_frame.emplace(v,f);
        }
        z.read(in);x.read(in);
        if (!in || fixed.at(Word{})!=0 || nw!=58) throw runtime_error("invalid Half-Gross recovery");
    }
    unsigned predict(uint64_t v,const Word& h) {
        Word key{h[0],h[1],v};
        if (auto it=fixed.find(key);it!=fixed.end()) return it->second;
        if (auto it=cache.find(key);it!=cache.end()) return it->second;
        array<array<double,4>,4> votes{};
        bool any=false;
        for (const auto& s:singles) {
            auto it=pairs.find(add(key,s.key));
            if (it==pairs.end()) continue;
            any=true;
            for (auto a: it->second) {
                unsigned l=a.logical^s.action.logical;
                for (int j=0;j<4;j++) votes[j][(l>>(2*j))&3]+=a.weight*s.action.weight;
            }
        }
        unsigned result=0;
        if (any) {
            for (int j=0;j<4;j++) {
                double best=numeric_limits<double>::infinity();
                unsigned best_frame=0;
                for (unsigned q=0;q<4;q++) {
                    double risk=votes[j][q^2]+.5*(votes[j][q^1]+votes[j][q^3]);
                    if (risk<best) {best=risk;best_frame=q;}
                }
                result |= best_frame << (2*j);
            }
        } else {
            const uint64_t low36=(uint64_t(1)<<36)-1;
            int xframe=x.find((h[0]>>36)|(h[1]<<28),2);
            int zframe=z.find(h[0]&low36,2);
            result=public_frame.at(v);
            for (int j=0;j<4;j++) {
                result ^= ((max(0,xframe)>>j)&1)<<(2*j);
                result ^= ((max(0,zframe)>>j)&1)<<(2*j+1);
            }
        }
        if (cache.size()>200000) cache.clear();
        cache.emplace(key,result);
        return result;
    }
};
