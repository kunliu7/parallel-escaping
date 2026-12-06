#include "hcnot.hpp"
#include "half_recovery.hpp"
#include <map>
#ifndef GROSS_SOFT_LANES
#define GROSS_SOFT_LANES 12
#endif
constexpr int lanes=GROSS_SOFT_LANES;
static_assert(lanes>=1 && lanes<=12);
struct Row {
    Word hard{},v{},h{}; U128 b=0; unsigned l=0; uint64_t key=0;
    void apply(const Row& r){
        hard=add(hard,r.hard);v=add(v,r.v);h=add(h,r.h);b^=r.b;l^=r.l;key^=r.key;
    }
};
struct ReceiverBranch{Row r;double p;int physical;};
struct Entry{Word v,h;unsigned l;int order,a,b;double prior;};
struct Metrics{
    double mass=0,joint=0;array<double,lanes> delta{};
    void include(double w,const array<double,lanes>& risk,double ref){
        mass+=w;double fail=0;
        for(int i=0;i<lanes;++i){delta[i]+=w*(risk[i]-ref);fail+=(1-fail)*risk[i];}
        joint+=w*fail;
    }
};
struct Source{
    double herald,base,pr[64],risk[64][2];
    explicit Source(const string& file){
        ifstream in(file);in>>herald>>base;
        for(int s=0;s<64;++s)in>>pr[s]>>risk[s][0]>>risk[s][1];
        if(!in||abs(accumulate(pr,pr+64,0.)-1)>1e-8)throw runtime_error("source");
    }
    void score(const Row& r,unsigned residual,double w,Metrics& m)const{
        array<double,lanes> risks;
        for(int i=0;i<lanes;++i){
            unsigned s=unsigned(r.b>>(6*i))&63,q=residual>>(2*i)&3;
            w*=pr[s];risks[i]=risk[s][q&1];if(q&2)risks[i]=1-risks[i];
        }
        m.include(w,risks,base);
    }
};
int main(int argc,char**argv){
    auto catalogue_key = [](const Row& r) {
#ifdef CLOSED_COMPARISON
        return Word{r.v[0], r.h != Word{}, 0};
#else
        return r.v;
#endif
    };
    if(argc!=8&&argc!=9)throw runtime_error("soft mode directory source shots seed output policies");
    string mode=argv[1],dir=argv[2]; Source src(argv[3]);uint64_t shots=stoull(argv[4]);mt19937_64 rng(stoull(argv[5])),hrng(38188370);
    ifstream ch(dir+"/channel.txt"),ca(dir+"/catalogue.txt");vector<ReceiverBranch> events;vector<Entry> entries;
    unordered_map<Word,int,Hash> ids;
    for(;;){
        Entry c;if(!(ca>>c.v[0]))break;ca>>c.v[1]>>c.v[2]>>c.h[0]>>c.h[1]>>c.h[2]>>c.l>>c.order>>c.a>>c.b>>c.prior;
        if(!ca||!ids.emplace(c.v,entries.size()).second)throw runtime_error("catalogue");entries.push_back(c);
    }
    array<uint64_t,192> salts;for(auto& x:salts)x=hrng();
    array<uint64_t,72> xsalts;for(auto& x:xsalts)x=hrng();
    auto xpart=[](const Row& r){return r.v[0] || (r.v[1]&255);};
    bool zonly=mode=="z_only"||mode=="z_full";
    double allzero=0,pref=0,logchange=0; vector<double> intensity,back;
    for(;;){
        ReceiverBranch s;if(!(ch>>s.r.hard[0]))break;uint64_t b1,b2;
        ch>>s.r.hard[1]>>s.r.hard[2]>>s.r.v[0]>>s.r.v[1]>>s.r.v[2]>>b1>>b2>>s.r.h[0]>>s.r.h[1]>>s.r.h[2]>>s.r.l>>s.p>>s.physical;
        if(!ch)throw runtime_error("channel");s.r.b=U128(b2)<<64|b1;
        for(int j=0;j<3;++j)for(uint64_t v=s.r.hard[j];v;v&=v-1)s.r.key^=salts[64*j+countr_zero(v)];
        if(zonly){for(uint64_t v=s.r.v[0];v;v&=v-1)s.r.key^=xsalts[countr_zero(v)];
            for(uint64_t v=s.r.v[1]&255;v;v&=v-1)s.r.key^=xsalts[64+countr_zero(v)];}
        bool seen=(s.r.hard!=Word{})||(zonly&&xpart(s.r));if(seen&&!s.r.key)throw runtime_error("fingerprint");
        allzero+=log1p(-s.p);if(seen)pref+=log1p(-s.p);
        // Sample native record events at physical odds. Reduce rare-event variance
        // for invisible branches, while retaining their exact likelihood ratio.
        bool integrate=mode=="integrate"||zonly;
        bool activated=seen||(integrate&&s.r.v!=Word{});
        if(integrate&&!seen&&activated)pref+=log1p(-s.p);
        double u=activated?s.p/(1-s.p):s.p;
        double tilt=seen?1.0:(activated?0.85:(s.r.v==Word{}?1.75:0.85));
#ifdef NOISE_RATE_PPM
        tilt *= seen ? max(1., 350./NOISE_RATE_PPM) : max(1., 900./NOISE_RATE_PPM);
#endif
        double z=1+(tilt-1)*u,prop=u*tilt/z;
        intensity.push_back(-log1p(-prop));back.push_back(-log(tilt));logchange+=log(z);
        events.push_back(s);
    }
    if(events.empty()||entries.empty())throw runtime_error("empty input");
#ifdef HALF_GROSS
    HalfRecovery decoder(dir);
    auto residual=[&](const Row& r,int){return decoder.predict(r.v[0],r.h)^r.l;};
#else
    Lookup look(dir+"/paired/decoder.txt");Expansion expansion(dir+"/paired",7);
    auto residual=[&](const Row& r,int id){auto& c=entries[id];return expansion.predict(add(r.h,c.h),lanes,look)^r.l^c.l;};
#endif
    ofstream out(argv[6]);out<<setprecision(17);
    if(mode=="exact"){
        vector<uint64_t> bad(entries.size()),count(entries.size());vector<Metrics> exact(entries.size());
        auto record=[&](const Row& r,double odds){auto it=ids.find(catalogue_key(r));if(it==ids.end())return;int id=it->second;
            unsigned err=residual(r,id);if(!r.b){++count[id];if(err)++bad[id];}
            src.score(r,err,odds,exact[id]);};
        unordered_map<Word,vector<int>,Hash> groups;
        record(Row{},1);
        for(int i=0;i<int(events.size());++i){
            const auto& e=events[i];groups[e.r.hard].push_back(i);
            if(e.r.hard==Word{})record(e.r,e.p/(1-e.p));
        }
        for(auto& [key,g]:groups)for(size_t i=0;i<g.size();++i)for(size_t j=0;j<i;++j){
            auto& a=events[g[i]];auto& b=events[g[j]];Row r=a.r;r.apply(b.r);
            record(r,(a.p/(1-a.p))*(b.p/(1-b.p)));
        }
        for(size_t i=0;i<entries.size();++i){auto& x=exact[i];out<<i<<' '<<bad[i]<<' '<<count[i]<<' '<<x.mass<<' '<<x.joint;
            for(double v:x.delta)out<<' '<<v;out<<'\n';}
        return 0;
    }
    if(mode!="sample"&&mode!="integrate"&&!zonly)throw runtime_error("unknown mode");
    ifstream policy(argv[7]);int plans;policy>>plans;if(!policy||plans<1)throw runtime_error("policy");
    vector<vector<int>> member(entries.size());
    for(int j=0;j<plans;++j){int n,id;policy>>n;for(int i=0;i<n;++i){policy>>id;member.at(id).push_back(j);}}
    if(!policy)throw runtime_error("bad policy");
    map<vector<int>,int> bucket_ids;
    vector<int> bucket(entries.size(),-1);
    for(size_t j=0;j<entries.size();++j)if(!member[j].empty()){
        auto it=bucket_ids.try_emplace(member[j],bucket_ids.size()).first;
        bucket[j]=it->second;
    }
    vector<Metrics> grouped(bucket_ids.size());
    vector<Metrics> results(plans);
    // Sum the zero/one/two DEM-event strata exactly using the current source cohort.
    string exact_file=argc==9 ? argv[8] : string(argv[6])+".exact";
    ifstream ex(exact_file);if(!ex)throw runtime_error("missing exact stratum");
    for(size_t j=0;j<entries.size();++j){
        int id;uint64_t bad,count;Metrics x;ex>>id>>bad>>count>>x.mass>>x.joint;
        for(auto& v:x.delta)ex>>v;
        if(!ex||id!=int(j))throw runtime_error("exact table mismatch");
        double w=shots*exp(allzero-pref);
        if(bucket[j]>=0){
            if(bad)throw runtime_error("distance violation");
            auto& r=grouped[bucket[j]];r.mass+=x.mass*w;r.joint+=x.joint*w;
            for(int i=0;i<lanes;++i)r.delta[i]+=x.delta[i]*w;
        }
    }
    Alias alias(intensity);poisson_distribution<int> pois(accumulate(intensity.begin(),intensity.end(),0.));
    vector<uint64_t> last(events.size(),UINT64_MAX);vector<int> vis;vis.reserve(64);
    array<uint64_t,64> piv{},sub{};uint64_t fallback=0;
    auto tally=[&](const Row& value,double weight,int count){
        if(count<=2 || (mode=="z_only"&&value.v==Word{}))return;
        auto it=ids.find(catalogue_key(value));if(it==ids.end()||bucket[it->second]<0)return;
        unsigned err=residual(value,it->second);
        src.score(value,err,weight,grouped[bucket[it->second]]);
    };
    vector<Row> free_rows;vector<uint64_t> free_masks;
    for(uint64_t s=0;s<shots;++s){
        Row r;int n=pois(rng),ns=0;vis.clear();free_rows.clear();free_masks.clear();double ll=logchange;
        for(int i=0;i<n;++i){int j=alias.draw(rng);if(last[j]==s)continue; last[j]=s;ll+=back[j];
            if(events[j].r.key||((mode=="integrate"||zonly)&&events[j].r.v!=Word{}))vis.push_back(j);else{r.apply(events[j].r);++ns;}}
        uint64_t combo=0,used=0,coins=rng();int nul=0;bool ok=vis.size()<=63;
        if(ok)for(int j=0;j<int(vis.size());++j){
            uint64_t v=events[vis[j]].r.key,m=uint64_t(1)<<j;
            while(v){int top=63-countl_zero(v);if(!(used&(uint64_t(1)<<top))){used|=uint64_t(1)<<top;piv[top]=v;sub[top]=m;break;}v^=piv[top];m^=sub[top];}
            if(!v){Word full{};for(auto u=m;u;u&=u-1)full=add(full,events[vis[countr_zero(u)]].r.hard);
                Word native{};if(zonly)for(auto u=m;u;u&=u-1)native=add(native,events[vis[countr_zero(u)]].r.v);
                if(full!=Word{} || (zonly&&(native[0]||(native[1]&255)))){ok=false;break;}
                if((mode=="integrate"||zonly) && free_rows.size()<9){
                    Row span;for(auto z=m;z;z&=z-1)span.apply(events[vis[countr_zero(z)]].r);
                    if(span.v!=Word{}){free_rows.push_back(span);free_masks.push_back(m);continue;}
                }
                if((coins>>nul)&1)combo^=m;++nul;}
        }
        if(ok){
            for(auto u=combo;u;u&=u-1)r.apply(events[vis[countr_zero(u)]].r);
            double weight=ldexp(exp(ll),nul);
            tally(r,weight,ns+popcount(combo));
            for(unsigned j=1;j<(1u<<free_rows.size());++j){
                int b=countr_zero(j);r.apply(free_rows[b]);combo^=free_masks[b];
                tally(r,weight,ns+popcount(combo));
            }
        }else{
            ++fallback;for(int j:vis)if(rng()&1){r.apply(events[j].r);++ns;}
            if(r.hard==Word{} && (!zonly||!xpart(r)))tally(r,ldexp(exp(ll),vis.size()),ns);
        }
    }
    for(auto const& [pols,b]:bucket_ids)for(int k:pols){
        results[k].mass+=grouped[b].mass;results[k].joint+=grouped[b].joint;
        for(int i=0;i<lanes;++i)results[k].delta[i]+=grouped[b].delta[i];
    }
    out<<shots<<' '<<src.herald<<' '<<src.base<<' '<<src.pr[0]<<' '<<exp(pref)<<' '<<fallback<<'\n';
    for(auto& x:results){out<<x.mass<<' '<<x.joint;for(auto y:x.delta)out<<' '<<y;out<<'\n';}
}
