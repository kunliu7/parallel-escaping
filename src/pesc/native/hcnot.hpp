#pragma once
#include "recovery.hpp"
struct Alias {
    vector<double> cut;vector<int> alias;
    Alias(const vector<double>& weights){
        size_t n=weights.size();double total=accumulate(weights.begin(),weights.end(),0.);
        vector<int> small,large;
        cut.reserve(n);alias.resize(n);
        for(size_t i=0;i<n;i++){cut.push_back(weights[i]*n/total);(cut[i]<1?small:large).push_back(i);}
        while(!small.empty()&&!large.empty()){
            int a=small.back(),b=large.back();small.pop_back();large.pop_back();
            alias[a]=b;cut[b]-=1-cut[a];(cut[b]<1?small:large).push_back(b);
        }
        for(auto l:{small,large})for(int i:l)cut[i]=1;
    }
    int draw(mt19937_64& rng){
        uint64_t u=rng(); unsigned i=(U128(uint32_t(u))*cut.size())>>32;
        return ((u>>32)*0x1p-32<cut[i])?i:alias[i];
    }
};
struct Lookup {
    ifstream table;
    unordered_map<Word,unsigned,Hash> map;
    AxisDecoder z,x;
    static istream& entries(ifstream& f,unordered_map<Word,unsigned,Hash>& m){
        int count;f>>count;m.reserve(2*count);
        for(int i=0;i<count;++i){Word h;unsigned l;f>>h[0]>>h[1]>>h[2]>>l;m.emplace(h,l);}
        return f;
    }
    Lookup(const string& path):table(path),z(entries(table,map)),x(table){if(!table)throw runtime_error("decoder file");}
    unsigned get(const Word& h,int k){
        auto it=map.find(h);if(it!=map.end())return it->second;
        U128 hx=(U128(h[1]&255)<<64)|h[0], hz=(U128(h[2])<<56)|(h[1]>>8);
        unsigned a=x.get(hz),b=z.get(hx),l=0;
        for(int i=0;i<k;i++)l|=((a>>i)&1)<<(2*i)|((b>>i)&1)<<(2*i+1);
        return l;
    }
};
#include "expanded.hpp"
