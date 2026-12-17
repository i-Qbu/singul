// A negative lookup is a proof of disjointness. Collisions can only reject extra documents.
#include <cstdint>
#include <cstddef>
using U=uint64_t;
extern "C" int probe(U* tab,size_t mask,const uint32_t* x,size_t n,int insert) {
    const U base=1000003;
    U h=0,pow=1;
    for(int k=0;k<13;++k)pow*=base;
    for(size_t i=0;i<n;++i){
        h=h*base+x[i]+1;
        if(i<12) continue;
        if(i>=13) h-=(x[i-13]+1)*pow;
        U key=h?h:1;
        U v=(key^(key>>30))*0xbf58476d1ce4e5b9ULL;
        v=(v^(v>>27))*0x94d049bb133111ebULL;
        size_t j=(v^(v>>31))&mask;
        for(size_t t=0;;t++,j=(j+1)&mask) {
            if(t>mask) return -1;
            if(!tab[j]){if(insert)tab[j]=key;break;}
            if(tab[j]==key){if(!insert)return 1;break;}
        }
    }
    return 0;
}
