#pragma once
#include "words.hpp"
#include <filesystem>
#include <string>
using namespace std;
using Path=filesystem::path;
using U128=unsigned __int128;
struct AxisHash {
    size_t operator()(U128 v) const {return uint64_t(v)^(uint64_t(v>>64)*0x9e3779b97f4a7c15ULL);}
};
struct AxisEntry {U128 h;unsigned l;};
struct AxisDecoder {
    vector<AxisEntry> data;
    vector<vector<AxisEntry>> touches=vector<vector<AxisEntry>>(72);
    unordered_map<U128,unsigned,AxisHash> radius3,extra;
    explicit AxisDecoder(istream& in){
        for(int q=0;q<144;q++){
            uint64_t lo,hi;unsigned l;in>>lo>>hi>>l;
            U128 h=(U128(hi)<<64)|lo;data.push_back({h,l});
            for(int j=0;j<72;j++)if((h>>j)&1)touches[j].push_back({h,l});
        }
        radius3.reserve(510000);
        auto put=[&](U128 s,unsigned l){auto [it,ok]=radius3.emplace(s,l);if(!ok&&l!=it->second)throw runtime_error("Conflicting Gross data correction at radius 3");};
        put(0,0);
        for(int i=0;i<144;i++){
            auto a=data[i];put(a.h,a.l);
            for(int j=0;j<i;j++){
                auto b=data[j];put(a.h^b.h,a.l^b.l);
                for(int k=0;k<j;k++)put(a.h^b.h^data[k].h,a.l^b.l^data[k].l);
            }
        }
    }
    int search(U128 h,int more){
        auto it=radius3.find(h);if(it!=radius3.end())return it->second;
        if(!more)return -1;
        int weight=popcount(uint64_t(h))+popcount(uint64_t(h>>64));
        if(weight>3*(3+more))return -1;
        int bit=uint64_t(h)?countr_zero(uint64_t(h)):64+countr_zero(uint64_t(h>>64));
        for(auto e:touches[bit]){
            int p=search(h^e.h,more-1);if(p>=0)return unsigned(p)^e.l;
        }
        return -1;
    }
    unsigned get(U128 h){
        auto it=radius3.find(h);if(it!=radius3.end())return it->second;
        auto known=extra.find(h);if(known!=extra.end())return known->second;
        int p=search(h,2);
        if(extra.size()>1000000)extra.clear();
        return extra[h]=p<0?0:p;
    }
};
struct Decoders {
    Recovery low;
    ifstream target_file;
    AxisDecoder z,x;
    unordered_map<Word,unsigned,Hash> exceptions;
    explicit Decoders(const Path& dir,bool read_table=false):low((dir/"low.txt").string()),target_file(dir/"target.txt"),z(target_file),x(target_file){
        if(!target_file)throw runtime_error("Invalid Gross data columns");
        if(read_table){
            ifstream in(dir/"cubic_overrides.txt");Word h;unsigned l;
            if(!in)throw runtime_error("Missing optimized recovery");
            while(in>>h[0]>>h[1]>>h[2]>>l)exceptions[h]=l;
        }
    }
    unsigned target(const Word& h){
        U128 hx=(U128(h[1]&255)<<64)|h[0];
        U128 hz=(U128(h[2])<<56)|(h[1]>>8);
        return (z.get(hx)<<8)|x.get(hz);
    }
    array<unsigned,3> predictions(const Word& h){
        auto low_it=low.lookup.find(h);
        if(low_it!=low.lookup.end())return {low_it->second,low_it->second,low_it->second};
        bool outside;auto base=low.decode(h,outside);auto native=target(h);
        auto it=exceptions.find(h);
        return {base,native,it==exceptions.end()?native:it->second};
    }
};
inline int loss16(unsigned l){
    unsigned x=l&255,z=l>>8;
    return popcount(x)+2*popcount(z&~x);
}
