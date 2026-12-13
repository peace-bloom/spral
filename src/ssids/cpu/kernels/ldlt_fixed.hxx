/** Fixed-order 1x1 LDL^T for rectangular CPU fronts. See LICENCE. */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__AVX__)
#include <immintrin.h>
#endif
#include "ssids/cpu/kernels/wrappers.hxx"

namespace spral { namespace ssids { namespace cpu {
namespace fixed_detail {

inline int width(int bs) { return bs >= 1 && bs <= 128 ? bs : 32; }

// Detect infinities and NaNs even when finite-math optimizations are enabled.
inline bool finite(double x) {
   static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559,
                 "Fixed LDLT requires binary64");
   std::uint64_t bits;
   std::memcpy(&bits, &x, sizeof(bits));
   return ((bits >> 52) & 2047u) != 2047u;
}

// The column remains unscaled until all trailing updates using it are done.
// This avoids reconstructing W=L*D by multiplying tiny L by a large pivot.
template<bool simd>
inline void update(double* c, const double* x, int len, double mult) {
   int i=0;
#if defined(__AVX__)
   if(simd) {
      const auto alpha = _mm256_set1_pd(mult);
      for(; i<=len-4; i+=4) {
         const auto z = _mm256_mul_pd(alpha, _mm256_loadu_pd(x+i));
         _mm256_storeu_pd(c+i, _mm256_sub_pd(_mm256_loadu_pd(c+i),z));
      }
   }
#endif
   for(; i<len; ++i) c[i] -= mult*x[i];
}

template<bool simd>
inline bool scale(double* x, int len, double inv) {
   int i=0;
#if defined(__AVX__)
   if(simd) {
      const auto alpha = _mm256_set1_pd(inv);
      const auto sign = _mm256_castsi256_pd(_mm256_set1_epi64x((std::numeric_limits<std::int64_t>::min)()));
      const auto inf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
      for(; i<=len-4; i+=4) {
         const auto z = _mm256_mul_pd(_mm256_loadu_pd(x+i),alpha);
         const auto valid = _mm256_cmp_pd(_mm256_andnot_pd(sign,z),inf,_CMP_LT_OQ);
         if(_mm256_movemask_pd(valid)!=15) return false;
         _mm256_storeu_pd(x+i,z);
      }
   }
#endif
   for(; i<len; ++i) {
      x[i] *= inv;
      if(!finite(x[i])) return false;
   }
   return true;
}

// Factor the first n columns in-place. Odd slots temporarily cache D for
// packing later panels. The caller clears them before exposing the factors.
template<bool simd>
inline int panel(int m, int n, double* a, int lda, double* d, double pivot_floor) {
   for(int j=0; j<n; ++j) {
      double* col = a + std::size_t(j)*lda;
      const double piv = col[j];
      if(!finite(piv) || piv==0.0 || std::abs(piv)<pivot_floor) return -1-j;
      const double inv = 1.0/piv;
      if(!finite(inv) || inv==0.0) return -1-j;
      const std::size_t pos = 2*std::size_t(j);
      d[pos] = inv;
      d[pos+1] = piv;
      col[j] = 1.0;
      for(int k=j+1; k<n; ++k) {
         double* target = a + std::size_t(k)*lda + k;
         update<simd>(target,col+k,m-k,col[k]*inv);
      }
      if(!scale<simd>(col+j+1,m-j-1,inv)) return -1-j;
   }
   return n;
}

} // namespace fixed_detail

// Workspace in doubles, not bytes. All pointers may be naturally double
// aligned. No allocation and no use of the unused upper triangle or padding.
inline std::size_t ldlt_fixed_work_size(int m, int n, int block_size) {
   const int b = fixed_detail::width(block_size);
   if(m<n || n<=b || b==1) return 0;
   return std::size_t(m)*b;
}

// Row tiles are independent and retain the complete inner dimension. Only
// called with workers>1 when no other SSIDS front is running. The library
// never changes the caller's process-wide BLAS settings.
inline void fixed_update(int m,int n,int k,double alpha,const double* a,int lda,
        const double* w,int ldw,double beta,double* c,int ldc,int workers,bool lower=false) {
   // A contribution consumes only i >= j. Omit columns to the right of
   // the entire row band, leaving the reduction dimension unchanged.
   constexpr int grain=192;
   const auto update_rows = [&](int first,int rows) {
      // Preserve the BLAS edge tiles on the last band.
      const int end=first+rows;
      const int cols=lower && end<m ? (std::min)(n,end) : n;
      host_gemm<double>(OP_N,OP_T,rows,cols,k,alpha,a+first,lda,w,ldw,beta,c+first,ldc);
   };
   if(workers<=1 || m<2*grain || double(m)*n*k<4000000.) {
      // Coalesce the tail so the final GEMM does not become a short strip.
      int first=0;
      if(lower)for(;m-first>=3*grain;first+=grain)update_rows(first,grain);
      update_rows(first,m-first);
      return;
   }
   const int chunks=(std::min)(workers,m/grain);
   const int stride=64*((m/64)/chunks);
   #pragma omp parallel for schedule(static) num_threads(chunks)
   for(int t=0;t<chunks;++t) {
      int first=t*stride, height=(t==chunks-1?m-first:stride);
      update_rows(first,height);
   }
}

// Input: lower triangle of the first n columns of a symmetric m-by-m front.
// Output: unit lower trapezoidal L and SSIDS d[2*k:2*k+2] = (1/D_k, 0).
// Work, a and d must not overlap. Returns n on success, -(k+1) on a bad
// column or -1 on invalid arguments. On failure discard the partial front.
inline int ldlt_fixed_factor(int m, int n, double* a, int lda, double* d,
                             double* work, int block_size, double pivot_floor, int workers=1) {
   if(m<0 || n<0 || n>m || !fixed_detail::finite(pivot_floor) || pivot_floor<0) return -1;
   if(n==0) return 0;
   if(!a || !d || lda<m) return -1;
   const int b = fixed_detail::width(block_size);
   if(b==1 || n<=b) {
      const int rc = b==1 ? fixed_detail::panel<false>(m,n,a,lda,d,pivot_floor)
                          : fixed_detail::panel<true>(m,n,a,lda,d,pivot_floor);
      if(rc<0) return rc;
   } else {
      if(!work) return -1;
      for(int j=0; j<n;) {
         const int nb = (std::min)(b,n-j);
         const int height = m-j;
         double* block = a + std::size_t(j)*lda + j;
         if(j>0) {
            // Left-looking update: for current J=[j,j+nb), pack
            // W=L[J,0:j] D[0:j], then subtract L[j:m,0:j] W^T.
            // Packed W and product together occupy exactly m*nb doubles.
            double* product = work + std::size_t(j)*nb;
            for(int k=0; k<j; ++k) {
               const double* x = a + std::size_t(k)*lda + j;
               double* w = work + std::size_t(k)*nb;
               const double piv = d[2*std::size_t(k)+1];
               for(int i=0; i<nb; ++i) w[i] = x[i]*piv;
            }
            fixed_update(height,nb,j,1.0,a+j,lda,work,nb,0.0,product,height,workers);
             for(int k=0; k<nb; ++k) {
               double* y = block + std::size_t(k)*lda;
               const double* x = product + std::size_t(k)*height;
               for(int i=k; i<height; ++i) y[i] -= x[i];
            }
         }
         double* db = d + 2*std::size_t(j);
         const int rc = fixed_detail::panel<true>(nb,nb,block,lda,db,pivot_floor);
         if(rc<0) return rc-j;
         if(height>nb) {
            // X L_JJ^T = F_below, then L_below = X D_J^{-1}.
            host_trsm<double>(SIDE_RIGHT,FILL_MODE_LWR,OP_T,DIAG_UNIT,
                              height-nb,nb,1.0,block,lda,block+nb,lda);
            for(int k=0; k<nb; ++k) {
               double* x = block + std::size_t(k)*lda + nb;
               if(!fixed_detail::scale<true>(x,height-nb,db[2*k])) return -1-j-k;
            }
         }
         j += nb;
      }
   }
   for(int k=0; k<n; ++k) d[2*std::size_t(k)+1] = 0.0;
   return n;
}

}}} // namespaces spral::ssids::cpu
