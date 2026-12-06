// Categorical physical-site parity sampling. Keeps the true number of physical faults.
#include "recovery.hpp"
#include <chrono>
using Hard=array<uint64_t,5>;
struct Alt {Hard h{};Word end{};unsigned in=0,l=0,b=0;};
struct Site {vector<Alt> alts;bool late;double p;};
struct State {Hard h{};Word end{};unsigned in=0,l=0,k=0,last=0,effective=0,effective_late=0;};
unsigned extract(const Hard& h,int off,int bits){
    if(!bits)return 0;
    auto part=h[off/64]>>(off%64);
    if(off%64+bits>64)part|=h[off/64+1]<<(64-off%64);
    return unsigned(part&((1<<bits)-1));
}
struct CategoricalBlock{
    int offset,width,m;
    vector<Site> sites;
    vector<double> joint,none;
    CategoricalBlock(int off,int width):offset(off),width(width),m(1<<width){}
    void prepare(){
        int n=sites.size();joint.assign((n+1)*m,0);joint[n*m]=1;
        none.resize(n+1);none[0]=1;
        for(int i=0;i<n;i++)none[i+1]=none[i]*(1-sites[i].p);
        for(int i=n-1;i>=0;i--){
            double p=sites[i].p;auto& opts=sites[i].alts;for(auto& o:opts)o.b=extract(o.h,offset,width);
            for(int s=0;s<m;s++){
                double sum=0;for(auto& o:opts)sum+=joint[(i+1)*m+(s^o.b)];
                joint[i*m+s]=(1-p)*joint[(i+1)*m+s]+p/opts.size()*sum;
            }
        }
        for(int i=0;i<=n;i++)for(int s=0;s<m;s++)joint[i*m+s]*=none[i];
    }
    double sample(State& e,mt19937_64& rng)const{
        unsigned s=extract(e.h,offset,width);int n=sites.size();
        double weight=joint[s];if(!weight||!n)return weight;
        int first=0;
        while(first<n){
            double cut=generate_canonical<double,53>(rng)*joint[first*m+s];
            if(!s && cut<none[n])break;
            int lo=first,hi=n;
            while(lo+1<hi){int mid=(lo+hi)/2;if(joint[mid*m+s]>cut)lo=mid;else hi=mid;}
            const auto& site=sites[lo];const auto& opts=site.alts;
            int index=0;
            if(opts.size()>1){
                if(!width)index=uniform_int_distribution<int>(0,opts.size()-1)(rng);
                else{
                    double sum=0,cdf[15];
                    for(int j=0;j<int(opts.size());j++)cdf[j]=sum+=joint[(lo+1)*m+(s^opts[j].b)];
                    if(!(sum>0))throw runtime_error("Categorical split");
                    index=upper_bound(cdf,cdf+opts.size()-1,generate_canonical<double,53>(rng)*sum)-cdf;
                }
            }
            auto& a=opts[index];for(int j=0;j<5;j++)e.h[j]^=a.h[j];
            e.end=add(e.end,a.end);e.in^=a.in;e.l^=a.l;e.k++;e.last+=site.late;
            if(a.in||a.l||a.h!=Hard{}||a.end!=Word{}){e.effective++;e.effective_late+=site.late;}
            s^=a.b;first=lo+1;
        }
        if(s)throw runtime_error("Uncleared parity block");
        return weight;
    }
};
template<class T> void write_array(ostream& out,const T& a){
    out<<'[';bool skip=true;for(auto&v:a){if(!skip)out<<',';skip=false;
        if constexpr(is_arithmetic_v<remove_cvref_t<decltype(v)>>)out<<v;else write_array(out,v);}out<<']';
}
int main(int argc,char**argv){
    if(argc!=9 && argc!=10)return 2;
    bool dem=argc==10 && string(argv[9])=="dem";
    Path dir=argv[1];ifstream ker(argv[2],ios::binary);ofstream out(argv[3]);
    uint64_t draws=stoull(argv[4]);mt19937_64 rng(stoull(argv[5]));
    int hard=stoi(argv[6]),cutoff=stoi(argv[7]),width=stoi(argv[8]);double p=.001;
    auto began=chrono::steady_clock::now();
    if(hard>320||hard<=0||width>10||width<=0)throw runtime_error("Model dimensions");
    Decoders dec(dir,true);
    vector<array<double,33>> source(1<<17);ker.read(reinterpret_cast<char*>(source.data()),source.size()*sizeof(source[0]));
    array<double,3> clear{};ker.read(reinterpret_cast<char*>(clear.data()),sizeof(clear));
    if(!ker)throw runtime_error("Seed kernel or clear-sector metadata");
    vector<CategoricalBlock> blocks;for(int i=0;i<hard;i+=width)blocks.emplace_back(i,min(width,hard-i));blocks.emplace_back(0,0);
    int nw=4;if(ifstream fmt(dir/"format.txt");fmt)fmt>>nw;
    if(nw!=4 && nw!=5)throw runtime_error("Detector word count");
    using Signature=array<uint64_t,10>;
    struct SH {size_t operator()(const Signature& s)const{uint64_t h=0;for(int i=0;i<int(s.size());i++)if(i!=4 || s[i])h=(h^s[i])*0x9e3779b97f4a7c15ULL;return h;}};
    unordered_map<Signature,double,SH> merged;
    auto append=[&](Site site){
        int first=hard;
        for(auto& a:site.alts)for(int j=0;j<nw;j++)if(a.h[j])first=min(first,64*j+countr_zero(a.h[j]));
        blocks[first==hard?blocks.size()-1:first/width].sites.push_back(std::move(site));
    };
    ifstream in(dir/"sites.txt");int tick,n;
    while(in>>tick>>n){
        Site site{{},tick>=cutoff,p};
        if(n!=1&&n!=3&&n!=15)throw runtime_error("Physical noise channel");
        for(int i=0;i<n;i++){
            Alt a;for(int j=0;j<nw;j++)in>>a.h[j];in>>a.in;for(auto& w:a.end)in>>w;in>>a.l;
            if(!in)throw runtime_error("Truncated physical site");
            if(dem){
                Signature sig={a.h[0],a.h[1],a.h[2],a.h[3],a.h[4],a.end[0],a.end[1],a.end[2],a.in,a.l};
                if(sig!=Signature{})merged[sig]+=2*log1p(-(n+1)*p/n)/(n+1);
            }else site.alts.push_back(a);
        }
        if(!dem)append(std::move(site));
    }
    for(auto& [sig,lp]:merged){
        Alt a{{sig[0],sig[1],sig[2],sig[3],sig[4]},{sig[5],sig[6],sig[7]},unsigned(sig[8]),unsigned(sig[9]),0};
        append({{a},false,-.5*expm1(lp)});
    }
    for(auto&b:blocks)b.prepare();
    constexpr int maxk=24;
    array<double,2> accept{},weight2{};
    array<array<array<double,8>,3>,2> lanes{};
    array<array<double,maxk>,2> count_k{};
    array<array<array<double,maxk>,3>,2> loss_k{};
    array<array<array<double,3>,3>,2> terminal_loss{};
    array<array<double,3>,2> terminal_pass{};
    array<array<array<double,4>,3>,2> time_loss{};
    array<array<array<double,maxk>,3>,2> effective_loss{};
    array<array<array<double,4>,3>,2> effective_time_loss{};
    array<double,3> clear_loss{};double clear_mass=0;
    const char* response_path=getenv("PESC_GROSS8_RESPONSE");
    vector<array<double,33>> response;
    if(response_path)response.resize(1<<17);
    for(uint64_t i=0;i<draws;i++){
        State e;double w=1;
        for(auto&b:blocks){w*=b.sample(e,rng);if(!w)break;}
        if(!w)continue;if(e.h!=Hard{})throw runtime_error("Physical parity");
        auto&s=source[e.in];
        if(!response_path && !s[0] && e.in)continue;
        auto preds=dec.predictions(e.end);
        if(response_path){
            auto& row=response[e.in];row[0]+=w;unsigned l=e.l^preds[2];
            for(int j=0;j<8;j++)row[1+4*j+((l>>j)&1)+2*((l>>(8+j))&1)]+=w;
        }
        int k=min(e.k,unsigned(maxk-1)),hgroup=e.end==Word{}?0:dec.low.lookup.count(e.end)?1:2;
        int phase=!e.k?0:!e.last?1:e.last==e.k?2:3;
        int ep=!e.effective?0:!e.effective_late?1:e.effective_late==e.effective?2:3;
        if(!e.in){
            double v=w*clear[0];clear_mass+=v;
            for(int d=0;d<3;d++){unsigned l=e.l^preds[d];double avg=0;
                for(int j=0;j<8;j++){unsigned x=(l>>j)&1,z=(l>>(8+j))&1;avg+=z?1-clear[1+x]:clear[1+x];}
                clear_loss[d]+=v*avg/8;
            }
        }
        for(int ideal=0;ideal<2;ideal++){
            double q=ideal?(e.in?0:w):w*s[0];if(!q)continue;
            accept[ideal]+=q;weight2[ideal]+=q*q;count_k[ideal][k]+=q;terminal_pass[ideal][hgroup]+=q;
            for(int d=0;d<3;d++){
                auto l=e.l^preds[d];double batch=0;
                for(int j=0;j<8;j++){
                    unsigned x=(l>>j)&1,z=(l>>(8+j))&1;
                    double v=ideal?w*(x?.5:z):w*s[1+4*j+x+2*z];
                    lanes[ideal][d][j]+=v;batch+=v/8;
                }
                loss_k[ideal][d][k]+=batch;terminal_loss[ideal][d][hgroup]+=batch;time_loss[ideal][d][phase]+=batch;
                effective_loss[ideal][d][min(e.effective,unsigned(maxk-1))]+=batch;
                effective_time_loss[ideal][d][ep]+=batch;
            }
        }
    }
    if(response_path){
        ofstream file(response_path,ios::binary);file.write(reinterpret_cast<const char*>(response.data()),response.size()*sizeof(response[0]));
        if(!file)throw runtime_error("Receiver response export");
    }
    out<<setprecision(17)<<"{\"draws\":"<<draws<<",\"seconds\":"<<chrono::duration<double>(chrono::steady_clock::now()-began).count();
    auto field=[&](const char* name,const auto& value){out<<",\""<<name<<"\":";write_array(out,value);};
    field("accept",accept);field("weight2",weight2);field("lane_mass",lanes);field("count_order",count_k);
    field("loss_order",loss_k);field("terminal_loss",terminal_loss);field("terminal_mass",terminal_pass);field("time_loss",time_loss);
    field("effective_loss",effective_loss);field("effective_time_loss",effective_time_loss);
    field("clear_loss",clear_loss);out<<",\"clear_mass\":"<<clear_mass<<",\"dem\":"<<(dem?"true":"false")<<",\"merged_events\":"<<merged.size()<<"}\n";
}
