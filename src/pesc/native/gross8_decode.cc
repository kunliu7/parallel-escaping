#include "recovery.hpp"
int main(int argc,char**argv){
    if(argc!=2)return 2;Decoders d(argv[1],true);Word h;
    while(cin>>h[0]>>h[1]>>h[2])cout<<d.predictions(h)[2]<<'\n';
}
