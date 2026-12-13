#ifndef SPRAL_STATIC_H_INCLUDED
#define SPRAL_STATIC_H_INCLUDED
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* CPU-only extension. One independent handle per concurrent caller. All public
 * indices are zero-based. Require sorted, duplicate-free, lower CSC with each
 * diagonal present. order[old] is the desired new position, or NULL for METIS.
 * Use the modified library only. The standard options structure is unchanged. */
enum { SPRAL_SSIDS_PIVOT_FIXED = 4 };
enum { SPRAL_STATIC_OK=0, SPRAL_STATIC_INVALID=-101, SPRAL_STATIC_ANALYSIS=-102,
       SPRAL_STATIC_PATTERN=-103, SPRAL_STATIC_NUMERIC=-104, SPRAL_STATIC_MEMORY=-105,
       SPRAL_STATIC_NO_FACTOR=-106, SPRAL_STATIC_INTERNAL=-107 };
struct spral_ssids_static_info {
    int nodes,levels,threads,maxfront,maxcols,negative,failed_node,failed_pivot;
    int64_t factor_bytes,contribution_bytes,unshared_bytes,scratch_bytes,refactors,successes,contiguous_runs;
};
/* Additive query, leaving the original static_info layout unchanged. The
 * scheduler uses at most requested_threads. A serial phase has no tree barrier.
 * In the WinLibs build, reserve room for OpenBLAS workers within a budget of 8.
 * Keep the BLAS thread setting constant over the lifetime of the plan. */
struct spral_ssids_schedule_info {
    int requested_threads,blas_threads,tree_height,tasks,stages,parallel_stages;
    int max_lanes,dense_workers,dense_fronts,largest_task;
};
int spral_ssids_static_get_schedule(const void* handle,struct spral_ssids_schedule_info* info);
/* Initialize *handle to NULL before calling. block_size=1 selects scalar LDLT. */
int spral_ssids_static_create(int n,const int64_t* ptr,const int* row,const int* order,
                              int nemin,int block_size,int threads,void** handle);
/* Each call invalidates the previous factors, including calls that fail. */
int spral_ssids_refactor_static(void* handle,const int64_t* ptr,const int* row,
                                const double* val,double small,int* negative);
/* RHS are column major, overwritten in-place. On failure discard output. */
int spral_ssids_static_solve(void* handle,int nrhs,double* x,int ldx);
int spral_ssids_static_get_info(const void* handle,struct spral_ssids_static_info* info);
void spral_ssids_static_free(void** handle);
#ifdef __cplusplus
}
#endif
#endif
