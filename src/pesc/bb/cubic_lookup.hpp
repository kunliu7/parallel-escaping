// The third-order table is written in three ascending syndrome runs.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
struct CubicLookup{
    using Row=std::array<uint64_t,3>;
    const Row* rows=nullptr;size_t size=0;
    std::vector<std::pair<size_t,size_t>> runs;
    static U key(const Row&r){return (U(r[1])<<64)|r[0];}
    CubicLookup(){
        const char* path=std::getenv("PESC_BB_CUBIC_TABLE");
        if(!path)return;
        int fd=open(path,O_RDONLY);if(fd<0)throw std::runtime_error("missing cubic table");
        struct stat st;fstat(fd,&st);size=st.st_size;
        if(!size||size%sizeof(Row))throw std::runtime_error("incomplete cubic table");
        rows=static_cast<const Row*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));close(fd);
        if(rows==MAP_FAILED)throw std::runtime_error("cannot map cubic table");
        size_t n=size/sizeof(Row),start=0;
        for(size_t i=1;i<n;i++)if(key(rows[i])<=key(rows[i-1])){runs.emplace_back(start,i);start=i;}
        runs.emplace_back(start,n);if(runs.size()>3)throw std::runtime_error("invalid cubic sort order");
    }
    int lookup(U h)const{
        for(auto [start,end]:runs){
            auto it=std::lower_bound(rows+start,rows+end,h,[](const Row&r,U h){return key(r)<h;});
            if(it!=rows+end && key(*it)==h)return int((*it)[2]);
        }
        return -1;
    }
    ~CubicLookup(){if(rows)munmap(const_cast<Row*>(rows),size);}
};
