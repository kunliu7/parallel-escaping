#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>
using namespace std;
using Word=array<uint64_t,3>;
Word add(Word a,const Word& b){for(int j=0;j<3;++j)a[j]^=b[j];return a;}
unsigned bits(const Word& a,int offset,int len){
    if(!len)return 0;
    auto w=a[offset/64]>>(offset%64);
    if(offset%64+len>64)w|=a[offset/64+1]<<(64-offset%64);
    return w&((1u<<len)-1);
}
struct Hash {size_t operator()(const Word& w)const{return w[0]^(w[1]*0x9E3779B97F4A7C15ULL)^(w[2]*0xBF58476D1CE4E5B9ULL);}};
struct Recovery {
    unordered_map<Word,unsigned,Hash> lookup,cache;
    struct Silent {Word h;unsigned l;int w;};
    vector<Silent> silent;
    explicit Recovery(const string& path){
        ifstream in(path);int n,m;in>>n>>m;lookup.reserve(2*n);
        for(int i=0;i<n+m;++i){
            Word h;unsigned l;in>>h[0]>>h[1]>>h[2]>>l;
            if(i<n)lookup[h]=l;
            else{int w;in>>w;silent.push_back({h,l,w});}
        }
        if(!in || lookup.at(Word{})!=0)throw runtime_error("Recovery input");
    }
    unsigned decode(const Word& h,bool& outside){
        auto it=lookup.find(h);outside=it==lookup.end();
        if(!outside)return it->second;
        if(auto i=cache.find(h);i!=cache.end())return i->second;
        int counts[8][4]{};
        for(auto& e:silent){
            auto o=lookup.find(add(e.h,h));if(o==lookup.end())continue;
            auto l=o->second^e.l;
            for(int i=0;i<8;++i)counts[i][((l>>i)&1)|(((l>>(8+i))&1)<<1)]+=e.w;
        }
        unsigned pred=0;int cost[4]={0,1,2,1};
        for(int i=0;i<8;++i){
            int min_loss=INT32_MAX,best=0;
            for(int c=0;c<4;++c){int x=0;for(int j=0;j<4;++j)x+=cost[c^j]*counts[i][j];if(x<min_loss){min_loss=x;best=c;}}
            pred|=(best&1)<<i|(best>>1)<<(8+i);
        }
        if(cache.size()>262144)cache.clear();
        return cache[h]=pred;
    }
};
