// Extra candidate corrections beyond every exactly certified zero-/one-/two-fault word.
struct Expansion {
    struct Witness { Word h; unsigned l; double mass; };
    vector<Witness> singles;
    unordered_map<Word,pair<unsigned,double>,Hash> pairs;
    unordered_map<Word,unsigned,Hash> cache;
    int radius;
    explicit Expansion(const string& folder,int radius):radius(radius){
        ifstream in(folder+"/third_inputs.txt");int n,m;in>>n>>m;
        if(!in)throw runtime_error("missing three-fault inputs");
        for(int i=0;i<n+m;i++){
            Witness w;in>>w.h[0]>>w.h[1]>>w.h[2]>>w.l>>w.mass;
            if(i<n)singles.push_back(w);else pairs.emplace(w.h,make_pair(w.l,w.mass));
        }
        if(!in)throw runtime_error("truncated three-fault inputs");
    }
    unsigned predict(const Word& h,int k,Lookup& decoder){
        if(auto i=decoder.map.find(h);i!=decoder.map.end())return i->second;
        if(auto i=cache.find(h);i!=cache.end())return i->second;
        double costs[12][4]{};bool any=false;
        for(auto const& s:singles){
            auto kv=pairs.find(add(h,s.h));if(kv==pairs.end())continue;
            any=true;unsigned l=s.l^kv->second.first;double v=s.mass*kv->second.second;
            for(int i=0;i<k;i++)costs[i][(l>>(2*i))&3]+=v;
        }
        unsigned result=0;
        if(any){
            for(int j=0;j<k;j++){
                unsigned best=0;double best_cost=1.e300;
                for(unsigned i=0;i<4;i++){
                    double value=costs[j][i^2]+.5*(costs[j][i^1]+costs[j][i^3]);
                    if(value<best_cost){best_cost=value;best=i;}
                }
                result|=best<<(2*j);
            }
        }else{
            U128 hx=(U128(h[1]&255)<<64)|h[0], hz=(U128(h[2])<<56)|(h[1]>>8);
            int a=decoder.x.search(hz,radius-3), b=decoder.z.search(hx,radius-3);
            a=max(a,0);b=max(b,0);
            for(int i=0;i<k;i++) result|=((a>>i)&1)<<(2*i)|((b>>i)&1)<<(2*i+1);
        }
        if(cache.size()>1000000)cache.clear();return cache[h]=result;
    }
};
