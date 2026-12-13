! Short-lived read-only view for the CPU static planner. All arrays belong to
! the standard SSIDS analysis object. The C++ side copies them before freeing it.
subroutine spral_ssids_static_view(handle,nn,sp,pa,rp,rl,np,nl,inv) bind(C)
  use iso_c_binding
  use spral_ssids_akeep, only: ssids_akeep
  implicit none
  type(c_ptr),value :: handle
  integer(c_int),intent(out) :: nn
  type(c_ptr),intent(out) :: sp,pa,rp,rl,np,nl,inv
  type(ssids_akeep), pointer :: a
  nn = 0
  if (.not.c_associated(handle)) return
  call c_f_pointer(handle,a)
  if (a%nnodes < 1 .or. a%inform%flag < 0) return
  if (.not.allocated(a%sptr) .or. .not.allocated(a%invp)) return
  if (a%sptr(a%nnodes+1) /= a%n+1) return
  sp=c_loc(a%sptr(1))
  pa=c_loc(a%sparent(1))
  rp=c_loc(a%rptr(1))
  rl=c_loc(a%rlist(1))
  np=c_loc(a%nptr(1))
  nl=c_loc(a%nlist(1,1))
  inv=c_loc(a%invp(1))
  nn=a%nnodes
end subroutine
