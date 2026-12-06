// Sample the categorical physical channels directly. Every Pauli at a site
// is exclusive; independent cultivated sources retain their measured sectors.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using U=unsigned __int128;
using U64=uint64_t;
using Path=filesystem::path;
struct Hash{
    size_t operator()(U a)const{
        U64 v=U64(a)^(U64(a>>64)*0x9e3779b97f4a7c15ULL);
        v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;return v^(v>>27);
    }
};
template<class T> using Map=unordered_map<U,T,Hash>;
using Set=unordered_set<U,Hash>;
U readword(istream &in){U64 hi,lo;in>>hex>>hi>>lo>>dec;return U(hi)<<64|lo;}
struct Effect{U v=0,h=0;unsigned l=0;};
Effect read_effect(istream &in){Effect e;e.v=readword(in);e.h=readword(in);in>>hex>>e.l>>dec;return e;}
struct Source{
    array<double,64> p,cdf;
    double risk[64][2],herald,raw;
    Source(Path path){ifstream in(path);in>>herald>>raw;double sum=0;
        for(int j=0;j<64;++j){in>>p[j]>>risk[j][0]>>risk[j][1];if(j)sum+=p[j];cdf[j]=sum;}
        if(!in||abs(sum+p[0]-1)>1e-9)throw runtime_error("invalid source table");
        for(double &v:cdf)v/=sum;cdf[63]=1;
    }
    unsigned frame(int s)const{
        unsigned best=0;double cost=risk[s][0];
        for(int z=0;z<2;z++)for(int x=0;x<2;x++){
            double c=z?1-risk[s][x]:risk[s][x];if(c<cost){cost=c;best=x+2*z;}
        }return best;
    }
};
struct Project{
    U lut[16][256]={};int n=0;
    Project(const vector<int>&axes,int a){for(size_t j=0;j<axes.size();j++)if(axes[j]==a){
        U dst=U(1)<<n++;for(int b=0;b<256;b++)if(b>>(j%8)&1)lut[j/8][b]|=dst;
    }}
    U get(U v)const{U x=0;for(int j=0;v;j++,v>>=8)x|=lut[j][uint8_t(v)];return x;}
};
struct Guess{double weight=0;unsigned l=0;};
struct Term{U h;unsigned l;double w;};
using Hist=map<unsigned,double>;
int first_bit(U x){return U64(x)?countr_zero(U64(x)):64+countr_zero(U64(x>>64));}

struct AxisDecoder{
    Map<Hist> weights;
    Map<Guess> near,cache;
    vector<Term> events;
    vector<Term> touches[128];
    void add(U h,unsigned l,double w){if(h&&w>0)weights[h][l]+=w;}
    static void put(Map<Guess>& table,U h,unsigned l,double w){
        auto &g=table[h];if(w>g.weight||(w==g.weight&&l<g.l))g={w,l};
    }
    void prepare(){
        vector<pair<U,Hist>> sorted(weights.begin(),weights.end());
        sort(sorted.begin(),sorted.end(),[](auto &a,auto &b){return a.first<b.first;});
        for(auto &[h,counts]:sorted)for(auto [l,w]:counts)events.push_back({h,l,w});
        near.reserve(events.size()*events.size()/3+1);
        for(size_t i=0;i<events.size();i++){
            auto a=events[i];put(near,a.h,a.l,a.w);
            for(size_t j=0;j<i;++j){auto b=events[j];put(near,a.h^b.h,a.l^b.l,a.w*b.w);}
            U v=a.h;while(v){int bit=first_bit(v);touches[bit].push_back(a);v&=v-1;}
        }
        near[0]={1,0};
    }
    Guess search(U s,int extra){
        auto hit=near.find(s);
        if(hit!=near.end())return hit->second;
        if(!extra)return {};
        // Every explanation must touch each odd syndrome bit. Branch on
        // the least populated column and keep the highest-weight hypothesis.
        int best=first_bit(s);
        for(U v=s;v;v&=v-1){int j=first_bit(v);if(touches[j].size()<touches[best].size())best=j;}
        Guess winner;
        for(auto &e:touches[best]){
            if(e.w<=winner.weight)continue;
            auto g=search(s^e.h,extra-1);double w=e.w*g.weight;
            if(w>winner.weight)winner={w,e.l^g.l};
        }
        return winner;
    }
    unsigned predict(U h){
        auto it=near.find(h);if(it!=near.end())return it->second.l;
        it=cache.find(h);if(it!=cache.end())return it->second.l;
        Guess g;
        for(int d=1;d<=3 && !g.weight;d++)g=search(h,d);
        if(cache.size()>300000)cache.clear();
        cache[h]=g;return g.l;
    }
};
#ifdef PESC_BB_ENABLE_CUBIC
#include "cubic_lookup.hpp"
#endif
struct Host{
#ifdef PESC_BB_ENABLE_CUBIC
    CubicLookup cubic;
#endif
    int k,n,nv,ns;unsigned mask;U halfmask;
    vector<array<U,64>> sectors;
    vector<vector<Effect>> sites;
    vector<int> axes;
    vector<Project> proj;
    AxisDecoder dec[2];
    Map<unsigned> hard;
    Map<int> classes;
    Set has_source,read_words;
    vector<Effect> reads;
    Host(Path folder,const Source& prior){
        ifstream in(folder/"model.txt");in>>k>>n>>nv>>ns;
        if(!in||nv>128||n>128||k>15)throw runtime_error("unsupported model");
        mask=(1u<<k)-1;halfmask=(U(1)<<(n/2))-1;int a;
        for(int j=0;j<nv;j++){in>>a;axes.push_back(a);}
        proj.emplace_back(axes,0);proj.emplace_back(axes,1);
        sectors.resize(k);
        for(auto &lane:sectors)for(auto &v:lane){v=readword(in);if(v)has_source.insert(v);}
        Map<Map<unsigned>> explanation;
        for(int i=0;i<ns;i++){
            int m;in>>m;vector<Effect> effects;
            for(int j=0;j<m;j++){auto e=read_effect(in);effects.push_back(e);
                for(int a=0;a<2;a++)dec[a].add(axis(e,a),part(e.l,a),.001/(.999*m));
                if(e.v){
                    auto &d=explanation[e.v];
                    auto [it,added]=d.emplace(e.h,e.l);if(!added&&it->second!=e.l)it->second=UINT32_MAX;
                }
            }sites.push_back(std::move(effects));
        }
        while(in>>ws && in.peek()!=EOF){auto e=read_effect(in);reads.push_back(e);}
        // Only a final-round meter flip is called a last-readout template.
        for(int j=0;j<n;j++)if(reads.at(j).v)read_words.insert(reads[j].v);
        for(auto &[v,b]:explanation){
            bool unique=all_of(b.begin(),b.end(),[](auto &x){return x.second!=UINT32_MAX;});
            classes[v]=has_source.count(v)?5:(!unique?4:(read_words.count(v)?1:2));
        }
        for(int j=0;j<k;j++)for(int s=1;s<64;s++){
            auto f=prior.frame(s);unsigned l=((f&1)<<j)|((f>>1)<<(j+k));
            Effect e{sectors[j][s],0,l};
            for(int a=0;a<2;a++)dec[a].add(axis(e,a),part(e.l,a),prior.p[s]/prior.p[0]);
        }
        for(int a=0;a<2;a++)dec[a].prepare();
        ifstream fixed(folder/"hard.txt");
        if(!fixed)throw runtime_error("Missing exact hard recovery");
        while(fixed>>ws && fixed.peek()!=EOF){U h=readword(fixed);unsigned l;fixed>>hex>>l>>std::dec;hard[h]=l;}
    }
    unsigned part(unsigned l,int a)const{return a?(l&mask):(l>>k);}
    U axis(const Effect &e,int a)const{
        return (proj[a].get(e.v)<<(n/2))|(a?e.h>>(n/2):e.h&halfmask);
    }
    int category(U v)const{if(!v)return 0;auto it=classes.find(v);return it==classes.end()?6:it->second;}
    unsigned predict(Effect e){
        if(!e.v){
#ifdef PESC_BB_ENABLE_CUBIC
            auto exact=cubic.lookup(e.h);if(exact>=0)return exact;
#endif
            auto it=hard.find(e.h);if(it!=hard.end())return it->second;}
        return (dec[0].predict(axis(e,0))<<k)|dec[1].predict(axis(e,1));
    }
};
struct Sum{
    double mass=0,joint=0,raw=0;vector<double> lanes;
    Sum(int k):lanes(k){}
    double score(double w,unsigned net,const vector<unsigned>&s,const Source&src){
        mass+=w;double good=1,total=0;int k=lanes.size();
        for(int j=0;j<k;j++){int x=net>>j&1,z=net>>(j+k)&1;
            double bad=src.risk[s[j]][x],unadjusted=(!s[j]&&!x)?src.raw:bad;
            if(z){bad=1-bad;unadjusted=1-unadjusted;}
            lanes[j]+=w*bad;total+=bad;raw+=w*unadjusted/k;good*=1-bad;
        }joint+=w*(1-good);return w*total/k;
    }
};
double uniform(mt19937_64 &r){return ((r()>>11)+.5)*0x1p-53;}
struct Gap{
    double inv;Gap(double p):inv(1/log1p(-p)){}
    int next(mt19937_64 &r)const{return int(log(uniform(r))*inv);}
};
void run(Host &m,const Source &src,U64 shots,unsigned seed,double p,Path out,Path policy={}){
    mt19937_64 rng(seed);double q=1-src.p[0];Gap lane_gap(q),site_gap(p);
    vector<unsigned> s(m.k);vector<Sum> sums(16,Sum(m.k));
    Map<int> locked;
    if(!policy.empty()){
        ifstream f(policy);if(!f)throw runtime_error("missing soft policy");
        while(f>>ws && f.peek()!=EOF){U v=readword(f);int group;f>>group;locked[v]=group;}
        for(int j=0;j<12;j++)sums.emplace_back(m.k);
    }
    auto record=[&](int arm,int cls,const Effect& e,double w){
        if(cls>=6)return;
        unsigned net=e.l^m.predict(e);
        sums[7*arm+cls].score(w,net,s,src);
        if(!locked.empty() && cls>0){
            auto it=locked.find(e.v);
            if(it!=locked.end())sums[16+6*arm+it->second].score(w,net,s,src);
        }
    };
    // Importance sampling of receiver fault count. Exact likelihood ratios
    // are used also for the matched noiseless arm (where no tilt is needed).
    double base=pow(.999/(1-p),m.ns),ratio=.001*(1-p)/(.999*p);
    vector<double> weights(64,base);for(size_t j=1;j<weights.size();j++)weights[j]=weights[j-1]*ratio;
    for(U64 shot=0;shot<shots;shot++){
        Effect e;fill(s.begin(),s.end(),0);
        for(int j=lane_gap.next(rng);j<m.k;j+=1+lane_gap.next(rng)){
            s[j]=lower_bound(src.cdf.begin()+1,src.cdf.end(),uniform(rng))-src.cdf.begin();e.v^=m.sectors[j][s[j]];
        }
        int cls=m.category(e.v);
        record(1,cls,e,1);
        int nf=0;
        for(int i=site_gap.next(rng);i<m.ns;i+=1+site_gap.next(rng)){
            auto &site=m.sites[i];auto &a=site[(U(rng())*site.size())>>64];
            e.v^=a.v;e.h^=a.h;e.l^=a.l;nf++;
        }
        cls=m.category(e.v);
        record(0,cls,e,weights.at(nf));
    }
    ofstream f(out);f<<setprecision(17);
    for(auto &r:sums){f<<r.mass<<" "<<r.joint<<" "<<r.raw;for(double x:r.lanes)f<<" "<<x;f<<"\n";}
}
int main(int argc,char**argv){
    if(argc!=8&&argc!=9){cerr<<"sample MODEL PRIOR SOURCE SHOTS SEED PROPOSAL_P OUT\n";return 2;}
    Source prior(argv[2]),src(argv[3]);Host m(argv[1],prior);
    run(m,src,stoull(argv[4]),stoul(argv[5]),stod(argv[6]),argv[7],argc==9 ? Path(argv[8]) : Path());return 0;
}
