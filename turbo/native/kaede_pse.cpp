// Progressive scale expansion with deterministic four-neighbour BFS.
#include <cstdint>
#include <vector>
extern "C" void pse(const uint8_t* masks,int32_t* labels,int k,int h,int w){
  int n=h*w;
  for(int s=k-2;s>=0;--s){
    std::vector<int> q; q.reserve(n);
    for(int i=0;i<n;++i) if(labels[i]>0) q.push_back(i);
    for(std::size_t j=0;j<q.size();++j){
      int i=q[j],x=i%w,y=i/w;
      int next[4]={i-w,i+w,i-1,i+1};
      bool ok[4]={y>0,y<h-1,x>0,x<w-1};
      for(int a=0;a<4;++a){int p=next[a];
        if(ok[a] && labels[p]==0 && masks[s*n+p]){labels[p]=labels[i];q.push_back(p);}
      }
    }
  }
}
