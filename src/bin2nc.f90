!==========================================
use netcdf
!$ use omp_lib
implicit none
! index CaMa
integer                       ::  iXX, iYY !, jXX, jYY, kXX, kYY, uXX, uYY
integer                       ::  nXX, nYY, nFL                   !! x-y matrix GLOBAL
real                          ::  gsize, csize                    !! grid size [degree]
real                          ::  west, north, east, south
character*128                 ::  buf
character*128                 ::  camadir, map, tag               !! CaMa dir , map[e.g.:glb_15min], tag[e.g. 1min, 15sec, 3sec]
character*128                 ::  river, station, id
integer                       ::  ix1, iy1, ix2, iy2
! integer                       ::  ngrid
integer                       ::  ios
integer                       ::  cnum, num, mwin

integer                       ::  year, mon, day
integer                       ::  syear, smon, sday, eyear, emon, eday
character*128                 ::  indir, outdir, expname, mapname, fname

integer                       ::  isleap, ens_num, ens !monthday, , leap, 
integer                       ::  i, N
character*8                   ::  yyyymmdd
character*8,allocatable       ::  daylist(:)
character*3                   ::  numch

real,allocatable              ::  opn(:,:,:), opnout(:,:,:), asm(:,:,:), asmout(:,:,:)
character*128                 ::  rlist, fout
character*128                 ::  buffer

! Declare arrays used later but not previously declared
real, allocatable             ::  arr(:,:)
real, allocatable             ::  d1lon(:), d1lat(:)
integer, allocatable          ::  dt(:)

integer                       :: ndates, t, e
integer                       :: ncid, dimid_time, dimid_ens, dimid_lat, dimid_lon
integer                       :: latid, lonid, timeid, varid
integer, dimension(4)         :: dimids
character(len=256)            :: outnc
character(len=128)            :: varname
real                          :: rmis = -9999.0


call getarg(1,buf)
read(buf,"(A)") expname
call getarg(2,buf)
read(buf,"(A)") mapname
call getarg(3,buf)
read(buf,"(A)") varname
call getarg(4,buf)
read(buf,*) year
call getarg(5,buf)
read(buf,*) ens_num ! number of ensemble
call getarg(6,buf)
read(buf,"(A)") camadir
call getarg(7,buf)
read(buf,"(A)") indir
call getarg(8,buf)
read(buf,"(A)") outdir
!==
fname=trim(camadir)//"/map/"//trim(mapname)//"/params.txt"
print *, fname
open(11,file=fname,form='formatted')
read(11,*) nXX
read(11,*) nYY
read(11,*) nFL
read(11,*) gsize
read(11,*) west
read(11,*) east
read(11,*) south
read(11,*) north
close(11)
!==
!allocate(opn(nXX,nYY,ens_num),opnout(N,nXX,nYY),asm(nXX,nYY,ens_num),asmout(N,nXX,nYY),daylist(N))
!================


!--------------------------
! Prepare lat/lon/time arrays
allocate(d1lon(nXX), d1lat(nYY))
do i = 1, nXX
    d1lon(i) = west + (dble(i) - 0.5d0) * gsize
end do
do i = 1, nYY
    d1lat(i) = north - (dble(i) - 0.5d0) * gsize
end do

!allocate(dt(ndates))
!do i = 1, ndates
!    dt(i) = i    ! days since start; user can replace with actual day-of-year
!end do

isleap=leap(year)
if (isleap==1) then
    allocate(daylist(366))
    ndates=366
else
    allocate(daylist(365))
    ndates=365
end if

num=1
do mon=1, 12
    eday=monthday(mon,isleap)
    do day=1, eday
        write(yyyymmdd,'(i4.4,i2.2,i2.2)') year,mon,day
        daylist(num)=yyyymmdd
        num=num+1
    end do
end do

!--------------------------
! Create NetCDF file
outnc = trim(outdir)//'/'//trim(expname)//"/"//trim(varname)//"_"//trim(adjustl(to_string(year)))//".nc"
call nccheck( nf90_create(trim(outnc), NF90_NETCDF4, ncid) )

! Define dimensions
call nccheck( nf90_def_dim(ncid, "time", ndates, dimid_time) )
call nccheck( nf90_def_dim(ncid, "ens",  ens_num,  dimid_ens) )
call nccheck( nf90_def_dim(ncid, "lat",  nYY,    dimid_lat) )
call nccheck( nf90_def_dim(ncid, "lon",  nXX,    dimid_lon) )

! Define coordinate variables
call nccheck( nf90_def_var(ncid, "lat", NF90_FLOAT, (/dimid_lat/), latid) )
call nccheck( nf90_put_att(ncid, latid, "long_name", "latitude") )
call nccheck( nf90_put_att(ncid, latid, "units", "degrees_north") )

call nccheck( nf90_def_var(ncid, "lon", NF90_FLOAT, (/dimid_lon/), lonid) )
call nccheck( nf90_put_att(ncid, lonid, "long_name", "longitude") )
call nccheck( nf90_put_att(ncid, lonid, "units", "degrees_east") )

! Time variable
call nccheck( nf90_def_var(ncid, "time", NF90_INT, (/dimid_time/), timeid) )
call nccheck( nf90_put_att(ncid, timeid, "long_name", "time") )
call nccheck( nf90_put_att(ncid, timeid, "units", "days since " // trim(adjustl(to_string(year))) // "-01-01 00:00") )

! Define main variable with dimensions (time, ens, lat, lon)
dimids = (/dimid_lon, dimid_lat, dimid_time, dimid_ens/)
call nccheck( nf90_def_var(ncid, trim(varname), NF90_FLOAT, dimids, varid) )

! Attributes for main variable (use helper functions)
call nccheck( nf90_put_att(ncid, varid, "long_name", trim(longname(trim(varname)))) )
call nccheck( nf90_put_att(ncid, varid, "units",     trim(units(trim(varname)))) )
call nccheck( nf90_put_att(ncid, varid, "_FillValue", rmis) )

! Enable compression + shuffle
call nccheck( nf90_def_var_deflate(ncid, varid, shuffle=1, deflate=1, deflate_level=9) )

call nccheck( nf90_enddef(ncid) )

! Write coordinate variables
call nccheck( nf90_put_var(ncid, lonid, d1lon) )
call nccheck( nf90_put_var(ncid, latid, d1lat) )
call nccheck( nf90_put_var(ncid, timeid, dt) )

!--------------------------
! Allocate data buffer
allocate(arr(nYY, nXX))

! Loop over dates and ensembles, read binary, write slice
do t = 1, ndates
    do e = 1, ens_num
        yyyymmdd = daylist(t)
        write(numch,'(i3.3)') e
        ! Note: arr is (nYY, nXX) as per netCDF convention
        ! assimilated
        fname=trim(indir)//"/"//trim(expname)//"/assim_out/outflw/assim/outflw"//trim(yyyymmdd)//"_"//numch//".bin"
        open(34,file=fname,form="unformatted",access="direct",recl=4*nXX*nYY,status="old",iostat=ios)
        if(ios==0)then
            read(34,rec=1) arr(:,:)
        else
            write(*,*) "no: ",trim(fname)
        end if
        close(34)
        ! Write into netCDF at (t,e,:,:)
        call nccheck( nf90_put_var(ncid, varid, arr, start=(/1, 1, t, e/), count=(/nXX, nYY, 1, 1/)) )
    end do
end do

! Close
call nccheck( nf90_close(ncid) )
print *, "NetCDF file created:", trim(outnc)

! Clean up
deallocate(arr, d1lat, d1lon, dt, daylist) ! rlist

contains

!*********************************
! Convert integer year to string
function to_string(i) result(s)
    integer, intent(in) :: i
    character(len=8) :: s
    write(s,'(I0)') i
end function to_string

!*********************************
! integer to zero-padded string (len digits)
function itoa(val, len) result(s)
    integer, intent(in) :: val, len
    character(len=len) :: s
    write(s,'(I0)') val
    ! pad-left with zeros if necessary
    if (len_trim(s) < len) then
        s = repeat('0', len - len_trim(s)) // adjustl(s)
    end if
end function itoa

!*********************************
! unique: compress dlist(1:n) to unique values in place, returns nuniq
subroutine unique(dlist, n, nuniq)
    character(len=8), intent(inout) :: dlist(:)
    integer, intent(in) :: n
    integer, intent(out) :: nuniq
    integer :: i, j, k
    character(len=8) :: tmp
    k = 0
    do i = 1, n
        tmp = dlist(i)
        ! ignore empty names
        if ( len_trim(tmp) == 0 ) cycle
        ! check if tmp already in first k entries
        do j = 1, k
            if (dlist(j) == tmp) then
                tmp = ""  ! mark duplicate
                exit
            end if
        end do
        if ( len_trim(tmp) == 0 ) cycle
        k = k + 1
        dlist(k) = tmp
    end do
    nuniq = k
    ! Shift/truncate array: clear entries beyond k
    do i = k+1, n
        dlist(i) = ""
    end do
end subroutine unique

!*********************************
! nccheck wrapper
subroutine nccheck(status)
    integer, intent(in) :: status
    if (status /= nf90_noerr) then
        print *, "NETCDF ERROR: ", trim(nf90_strerror(status))
        stop "netcdf error"
    end if
end subroutine nccheck

!*********************************
! longname helper (simple mapping, extend as needed)
function longname(vn) result(ln)
    character(len=*), intent(in) :: vn
    character(len=128) :: ln
    if ( index(vn, "out") > 0 ) then
        ln = trim(vn) // " outflow"
    else
        ln = trim(vn)
    end if
end function longname

!*********************************
! units helper (simple mapping, extend as needed)
function units(vn) result(u)
    character(len=*), intent(in) :: vn
    character(len=32) :: u
    if ( index(vn, "out") > 0 ) then
        u = "m3 s-1"
    else
        u = "unknown"
    end if
end function units
!*********************************
function monthday(imon,leap)
    implicit none
    integer                        :: imon, leap, monthday
    ! ================================================
    ! Calculation for months except February
    ! ================================================
    if(imon.eq.4.or.imon.eq.6.or.imon.eq.9.or.imon.eq.11)then
        monthday=30
    else
        monthday=31
    end if
    ! ================================================
    ! Calculation for February
    ! ================================================
    if ( leap.eq.1)then
        if (imon.eq.2)then
            monthday=29
        end if
    else
        if (imon.eq.2)then
            monthday=28
        end if
    end if
    return
end function monthday
!*********************************
function leap(year)
    implicit none
    integer                        :: year,leap
    !real                           :: mod
    !--
    ! days of the year
    ! normal : 365
    ! leap   : 366
    leap=0
    if (mod(dble(year),4.0)   == 0) leap=1
    if (mod(dble(year),100.0) == 0) leap=0
    if (mod(dble(year),400.0) == 0) leap=1
    return
end function leap
!*********************************
end program