program bin2nc_yearly_cli
!$ use omp_lib
use netcdf
implicit none
character(len=128)                    :: fname,buf,camadir,outdir
character(len=32)                     :: outname,varname,mapname,inname
character(len=4)                      :: yyyy
integer                               :: year,syear,eyear,dyear
integer                               :: smonth,sday,shour,smin
character(len=128)                    :: longname,tag,ctime
character(len=8)                      :: units
!-map variables
real                                  :: gsize,west, north, east, south ! map boundries
integer                               :: latpx,lonpx,nflp    ! pixel size, calculated
real,allocatable                      :: globaltrue(:,:,:)
integer*4                             :: i,j!,i_m,j_m,pixel
integer                               :: days,ios,N!,countnum
integer                               :: ncid,timeid,varid,latid,lonid
integer                               :: ix,iy,nx,ny
integer,allocatable                   :: dt(:)
real,allocatable                      :: d1lat(:), d1lon(:)
integer,dimension(3)                  :: start,count
real,parameter                        :: rmis=1.0e20
!====================================================

! --------------------------
! Parameters
integer, parameter :: nx=400, ny=200
integer, parameter :: nens=20
character(len=256) :: datadir
character(len=256) :: year, varname, expname
! --------------------------

! NetCDF
integer :: ncid, varid, dimid_time, dimid_ens, dimid_y, dimid_x
integer :: dimids(4), ierr

! Data buffer
real, allocatable :: arr(:,:)
character(len=256) :: fname, outnc
integer :: iunit, t, e, ntime
character(len=8), allocatable :: date_list(:)
integer :: i, file_count, nfiles
character(len=256), allocatable :: files(:)

! --------------------------
! Read command-line arguments
if(iargc() < 3) then
    print *, "Usage: ./bin2nc YYYY varname expname"
    stop
end if
call getarg(1, year)
call getarg(2, varname)
call getarg(3, expname)
datadir = "./"

! --------------------------
! Scan directory for matching files
call system("ls " // trim(datadir) // "/" // trim(varname) // trim(year) // "*.bin > filelist.txt")
open(unit=10, file="filelist.txt", status='old')
nfiles = 0
do
    read(10,'(A)',iostat=ierr) fname
    if(ierr /= 0) exit
    nfiles = nfiles + 1
end do
close(10)

allocate(files(nfiles))
open(unit=10, file="filelist.txt", status='old')
do i=1,nfiles
    read(10,'(A)') files(i)
end do
close(10)
call system("rm filelist.txt")

! Extract unique dates
allocate(date_list(nfiles))
file_count = 0
do i=1,nfiles
    ! Filename example: outflow20241231_001.bin
    date_list(i) = files(i)(len_trim(varname)+1:len_trim(varname)+8)
end do
call unique(date_list, nfiles, ntime)

print *, "Found ", ntime, " days for year ", year

! --------------------------
! Allocate data buffer
allocate(arr(ny,nx))

! Output NetCDF filename
outnc = trim(expname)//"_"//trim(varname)//"_"//trim(year)//".nc"

! --------------------------
! Create NetCDF
ierr = nf90_create(outnc, NF90_CLOBBER, ncid)
ierr = nf90_def_dim(ncid,"time",ntime,dimid_time)
ierr = nf90_def_dim(ncid,"ens",nens,dimid_ens)
ierr = nf90_def_dim(ncid,"y",ny,dimid_y)
ierr = nf90_def_dim(ncid,"x",nx,dimid_x)

dimids = (/dimid_time,dimid_ens,dimid_y,dimid_x/)
ierr = nf90_def_var(ncid,varname,NF90_FLOAT,dimids,varid)
ierr = nf90_def_var_deflate(ncid,varid,shuffle=1,deflate=1,deflate_level=9)
ierr = nf90_enddef(ncid)

! --------------------------
! Loop over dates and ensembles
do t=1,ntime
    do e=1,nens
        fname = trim(datadir)//"/"//trim(varname)//trim(date_list(t))//"_"//adjustl(itoa(e,3))//".bin"
        open(newunit=iunit,file=fname,access='stream',form='unformatted',status='old')
        read(iunit) arr
        close(iunit)

        ierr = nf90_put_var(ncid,varid,arr,start=(/t,e,1,1/),count=(/1,1,ny,nx/))
    end do
end do

ierr = nf90_close(ncid)
deallocate(arr, date_list, files)
print *, "NetCDF file ", trim(outnc), " created successfully."

contains
!*********************************
function itoa(val,len)
integer, intent(in) :: val,len
character(len=len) :: itoa
write(itoa,'(I0)') val
end function itoa
!*********************************
subroutine unique(dlist, n, nuniq)
character(len=8), intent(inout) :: dlist(:)
integer, intent(in) :: n
integer, intent(out) :: nuniq
integer :: i,j,k
character(len=8) :: tmp
k = 0
do i=1,n
    tmp = dlist(i)
    do j=1,k
        if(dlist(j) == tmp) cycle
    end do
    k = k + 1
    dlist(k) = tmp
end do
nuniq = k
end subroutine unique
!*********************************
subroutine nccheck(status)
use netcdf
implicit none
integer, intent ( in)          :: status
!=============================
if(status /= nf90_noerr) then
print *, trim(nf90_strerror(status))
stop "Stopped"
end if
end subroutine nccheck
!*********************************
end program bin2nc_yearly_cli
