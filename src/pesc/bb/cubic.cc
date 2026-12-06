// Exact physical third-order hard recovery on an arbitrary row-receiver model.
// Use Newton identities on the grouped physical fault signatures.
#define main frozen_sample_entry
#include "sample.cc"
#undef main
using Weight=int64_t;
using Mass=Map<Weight>;
using Groups=Map<Mass>;
void convolve(Mass &out,Groups &left,Groups &right,int sign){
    for(auto &[v,a]:left){auto it=right.find(v);if(it==right.end())continue;
        for(auto &[h,x]:a)if(x)for(auto &[g,y]:it->second)if(y)out[h^g]+=sign*x*y;}
}
struct Term3{U v,key;Weight w;};
using Entry=pair<U,Weight>;
vector<Entry> flatten(Mass &m){
    vector<Entry> result;result.reserve(m.size());
    for(auto [h,w]:m)if(w)result.emplace_back(h,w);
    m.clear();m.rehash(0);sort(result.begin(),result.end());return result;
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    Path dir=argv[1],dest=argv[2];ifstream in(dir/"model.txt");int k,n,nv,ns;in>>k>>n>>nv>>ns;
    if(n+2*k>=128||nv>128)throw runtime_error("model width");
    for(int i=0,x;i<nv;i++)in>>x;
    for(int i=0;i<k*64;i++)readword(in);
    Groups s1,t2,t3,pairs;
    for(int i=0;i<ns;i++){
        int count;in>>count;int m=count+1;Weight w=15/count;
        for(int j=0;j<count;j++){auto e=read_effect(in);U h=(e.h<<(2*k))|e.l;
            s1[e.v][h]+=w;t2[e.v][h]+=w*w*(m-2);if(!e.v)t3[0][h]+=w*w*w*(m*m-3*m+3);}
        t2[0][0]+=w*w*(m-1);t3[0][0]+=w*w*w*(m*m-3*m+2);
    }
    vector<Term3> events;for(auto &[v,group]:s1)for(auto [h,w]:group)events.push_back({v,h,w});
    for(size_t i=0;i<events.size();i++){auto a=events[i];pairs[0][0]+=a.w*a.w;
        for(size_t j=0;j<i;j++){auto b=events[j];U v=a.v^b.v;if(!v||s1.count(v))pairs[v][a.key^b.key]+=2*a.w*b.w;}}
    for(auto &[v,g]:t2)if(!v||s1.count(v))for(auto [h,w]:g)pairs[v][h]-=w;
    for(auto &[v,g]:pairs)for(auto &[h,w]:g){if(w<0||w%2)throw runtime_error("pair weights");w/=2;}
    Mass triple=std::move(t3[0]);convolve(triple,s1,pairs,1);convolve(triple,t2,s1,-1);
    for(auto &[h,w]:triple){if(w<0||w%3)throw runtime_error("triple weights");w/=3;}
    vector<vector<Entry>> orders={flatten(s1[0]),flatten(pairs[0]),{}};
    s1.clear();t2.clear();pairs.clear();orders[2]=flatten(triple);
    Map<unsigned> fixed;U mask=(U(1)<<(2*k))-1;ofstream table(dest,ios::binary);ofstream log(dest.string()+".stats");
    for(int d=0;d<3;d++){auto &dist=orders[d];double total=0,loss=0;
        for(size_t begin=0;begin<dist.size();){
            U h=dist[begin].first>>(2*k);size_t end=begin+1;
            while(end<dist.size()&&(dist[end].first>>(2*k))==h)end++;
            unsigned correction=0;
            if(h&&fixed.count(h))correction=fixed[h];
            else if(h){
                for(int j=0;j<k;j++){array<Weight,4> cost{};
                    for(size_t q=begin;q<end;q++){unsigned l=dist[q].first&mask;
                        for(unsigned f=0;f<4;f++){
                            int x=((l>>j)^f)&1,z=((l>>(j+k))^(f>>1))&1;
                            cost[f]+=dist[q].second*(x?1:2*z);}}
                    unsigned f=min_element(cost.begin(),cost.end())-cost.begin();correction|=((f&1)<<j)|((f>>1)<<(j+k));}
            }
            if(!fixed.count(h)){
                U64 row[3]={U64(h),U64(h>>64),correction};
                table.write(reinterpret_cast<const char*>(row),sizeof(row));
                if(d<2)fixed[h]=correction;
            }
            for(size_t q=begin;q<end;q++){unsigned l=(dist[q].first&mask)^correction;
                unsigned x=l&((1u<<k)-1),z=l>>k;
                loss+=dist[q].second*(popcount(x)+2*popcount(z&~x));total+=dist[q].second;}
            begin=end;
        }
        log<<d+1<<" "<<setprecision(17)<<total/pow(15.,d+1)<<" "<<loss/(2*k*pow(15.,d+1))<<"\n";
    }
}
