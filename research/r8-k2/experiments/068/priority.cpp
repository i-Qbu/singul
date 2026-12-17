// Rank clusters by frequency of the most widely repeated 13-character window.
// Approximate counts only affect allocation. The final exclusion tests never use them.
#include <cstdint>
#include <cstddef>
using U=uint64_t;
struct Entry {uint16_t last,count;};
extern "C" int rank13(Entry* table,U mask,const uint32_t* x,size_t n,uint16_t id){
  U h=0,b=1000003,p=1;
  for(int i=0;i<13;i++) p*=b;
  int high=0;
  for(size_t i=0;i<n;i++){
    h=h*b+x[i]+1;
    if(i<12)continue;
    if(i>=13)h-=(x[i-13]+1)*p;
    auto& v=table[((h^(h>>32))*0x9E3779B97F4A7C15ULL>>16)&mask];
    if(id && v.last!=id){v.last=id;v.count++;}
    if(v.count>high)high=v.count;
  }
  return high;
}
