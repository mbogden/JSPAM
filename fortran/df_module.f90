!
!     ----------------------------------------------------------------
!     ----------------------------------------------------------------
!
module df_module
!     
!
!     -----Description: dynamical friction module
!
!
!
!     ----------------------------------------------------------------
!
  use parameters_module
  implicit none
!
!     -----Variable declarations
!          ---------------------
!
    integer (kind=4), parameter :: nnn = 10000
    real (kind=8), dimension(nnn) :: rad    
    real (kind=8), dimension(nnn) :: rho_halo, mass_halo
    real (kind=8), dimension(nnn) :: rho_disk, mass_disk
    real (kind=8), dimension(nnn) :: rho_bulge, mass_bulge
    real (kind=8), dimension(nnn) :: rho_total, mass_total
    real (kind=8), dimension(nnn) :: masses, radius, density
    real (kind=8), dimension(nnn) :: vr2, vr, new_vr2, new_vr
    real (kind=8), dimension(nnn) :: acceleration, acceleration_particle
    real (kind=8), dimension(nnn) :: new_mass, new_rho, phi

    real (kind=8), parameter :: rs_internal = 10.0d0

    real (kind=8) :: pscale

    real (kind=8) :: lnl

! SIMR: the mass model, settable from Python through simr_interface (set_mass_model).
! The defaults are Wallin's values, exactly as init_distribution used to set them (hbulge and mbulge
! were single-precision literals), so programs that never set them get the original results.
    real (kind=8) :: mm_lnl = 0.001d0
    real (kind=8) :: mm_rchalo = 10.0d0
    real (kind=8) :: mm_mhalo = 5.8d0
    real (kind=8) :: mm_mbulge = 0.3333
    real (kind=8) :: mm_hbulge = 0.2
    real (kind=8) :: mm_hdisk = 1.0d0
! SIMR: what the tables are divided by. 0: Wallin's fixed 7.13333 (the sum of the default masses, so
! changing a mass changes the galaxy's total). 1: this model's actual total, so the galaxy's mass is 1.
    integer (kind=4) :: mass_normalization = 0
! SIMR: each galaxy's size, as a multiple of the unit galaxy's. A galaxy of size s has the unit galaxy's
! mass profile stretched by s at the same total mass: M(<r) = M * m(r / s). 1 is the original.
    real (kind=8) :: size_scale1 = 1.0d0
    real (kind=8) :: size_scale2 = 1.0d0
! SIMR: the force past the galaxy's edge (the last row that holds mass, edge_row). 0: read from the table
! and capped at its last row, so it stops falling at r = 10 (the original). 1: falls as 1/r**2 from the edge.
    integer (kind=4) :: far_force_mode = 0
    integer (kind=4) :: edge_row = 2000
! SIMR: the size of the galaxy whose disk PROFILE is building, for circular_velocity
    real (kind=8) :: profile_scale = 1.0d0
! SIMR: how the disk particles are spread: their surface density falls as 1/r**disk_power (distrb, option 1).
! 1 is the original, 1/r. 0 is a uniform disk. Only where the particles start changes; they have no mass.
    real (kind=8) :: disk_power = 1.0d0
! SIMR: the unit galaxy's local density and isotropic Jeans velocity dispersion (sigma**2), in SPAM units,
! row by row like the other tables, and 0 past the edge. Built from new_mass, the mass the gravity uses.
! Wallin's friction reads new_rho and new_vr2 instead, which are neither (see docs/spam_physics.md).
    real (kind=8), dimension(nnn) :: true_rho, true_sigma2
! SIMR: dynamical friction's form. 0: Wallin's, strength lnl (the original). 1: Chandrasekhar's standard
! formula with this ln_lambda, summed over both galaxies: each is slowed by the other's halo (chandra_drag).
! 2: the same with each density averaged over the other galaxy's body (overlap_drag). 3: Wallin's intent,
! mode 1's secondary term alone (his formula with his table mistakes fixed).
    integer (kind=4) :: friction_mode = 0
    real (kind=8) :: ln_lambda = 1.0d0
! SIMR: friction_mode 2's tables against r, the distance between the centers, on n_ov points from 0 to
! the two edges' sum, for galaxies of mass 1: ov_o, the overlap of the two densities (the integral of
! rho1 rho2 over all space), and ov_s1, ov_s2, each halo's sigma**2 weighted by the overlap. Rebuilt
! (init_overlap) when the sizes or the mass model differ from ov_key, what they were built for.
    integer (kind=4), parameter :: n_ov = 1201
    real (kind=8), dimension(n_ov) :: ov_o, ov_s1, ov_s2
    real (kind=8) :: ov_dr = 0.0d0, ov_edge = 0.0d0
    real (kind=8), dimension(9) :: ov_key = -1.0d0
!
!     ----------------------------------------------------------------
!
CONTAINS
!
!     ----------------------------------------------------------------
!

!
!     ----------------------------------------------------------------
!     ----------------------------------------------------------------
!
  subroutine init_distribution
!     
!
!     -----Description: initializes the distribution 
!
!
!          on input:  
!
!          on output:
!          
!
!     ----------------------------------------------------------------
!
    implicit none
!
!     -----Variable declarations
!          ---------------------
!


!
!     ----------------------------------------------------------------
!
    real (kind=8) :: rmax
    real (kind=8) :: mold, dmold, mtot
    real (kind=8) :: rscale
    real (kind=8) :: dx, x
    real (kind=8) :: alphahalo, qhalo, gammahalo, mhalo, rchalo, rhalo, epsilon_halo
    real (kind=8) :: zdisk, hdisk, zdiskmax
    real (kind=8) :: hbulge, mbulge
    real (kind=8) :: rho_tmp
    real (kind=8) :: G, factor
    real (kind=8) :: r, m, sqrtpi
    real (kind=8) :: p1, rd, rho_local
    real (kind=8) :: p, rr, dr, rh, dp, mnew, dm
    real (kind=8) :: acc_merge, rad_merge, acc

    integer (kind=4) :: j, nmax, k, nmerge, ntotal, jj
    real (kind=8) :: norm
    real (kind=8) :: rsp, drsp, dmdr   ! SIMR: for true_rho and true_sigma2



!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!3
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!3

!!!!!
! set the constant for dynamical friction
    lnl = 0.00d0
! default for Merger Zoo
    lnl = 0.001d0
    lnl = mm_lnl   ! SIMR

!!!!!
! set up the parameters for the halo
    mhalo = mm_mhalo   ! SIMR: was 5.8d0
    rhalo = 10.0d0
    rchalo = mm_rchalo   ! SIMR: was 10.0d0
    gammahalo = 1.0d0
    epsilon_halo = 0.4d0 
    SqrtPI = sqrt(pi)

!!!!!
! derive additional constants
    qhalo = gammahalo / rchalo
    alphahalo = 1.0d0 / ( 1.0d0 - SqrtPI * qhalo * exp(qhalo**2) * (1.0d0 - erf(qhalo)) )

!!!!!
! set the integration limits and zero integration constants
    rmax = 20
    nmax = 2000
    dr = rmax / (nmax)
    mold = 0

    rscale = 5
!    ntotal = nmax * rscale
    ntotal = nnn

!!!!!
! set the limits for integration, and zero integration constants
    k = nmax / 2
    dx = 1.0  / k
    x = 0.0d0
    dmold = 0.0d0
    mtot = 0.0d0
    rad = 0.0d0
    m = 0.0d0
    G = 1
    

!!!!!
! set the fundamental disk parameters
    zdisk = 0.2
    zdiskmax = 3.5
    hdisk = mm_hdisk   ! SIMR: was 1.0
    

!!!!!
! set the fundamental bulge parameters
    hbulge = mm_hbulge   ! SIMR: was 0.2
    mbulge = mm_mbulge   ! SIMR: was 0.3333
    
    
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!3
!!!!! set up the radius array
    do j = 1, nmax
      x = x + dx
      rad(j)= x * rchalo
    end do

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!3
!!!!!
 
   dr = rad(2) - rad(1)
   dx = dr / rchalo 
   
   do j = 1, nmax

! set the position
      r = rad(j)
      x = r / rchalo

! calculate the local rho based 
      rho_tmp = alphahalo / (2*SqrtPI**3 ) * (exp(-x**2) / (x**2 + qhalo**2))

! renormalize for the new halo size
      rho_tmp = rho_tmp / ( rchalo * rchalo * rchalo) 

! calculate mass in local shell, and update total mass
!      dm = rho_tmp * 4 * pi * x * x *dx
      dm = rho_tmp * 4 * pi * r * r *dr
      mtot = mtot + dm

! store values in an array
      rho_halo(j) = rho_tmp * mhalo 
      mass_halo(j) = mtot * mhalo
    end do

!!!!!
! now calculate the potential
    do j = 1, nmax
      r = rad(j)
      m = mass_halo(j)
      p1 = -G * m / r
      phi(j) = p1

    end do


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!3
! disk model

!!!!!
! loop over the distribution
    do j = 1,nmax

! set the radius
      rd = rad(j)
  
! find the local density in the disk
      rho_local  = exp(-rd/hdisk)/ (8*pi*hdisk**2.0d0) 
      rho_disk(j) = rho_local
      
! find the mass in the spherical shell
      mnew = 4 * pi * rho_local * rd *rd * dr
      
      mass_disk(j) = mnew + mold
      mold = mass_disk(j)
    end do




!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!3
! bulge model

!!!!!
! loop over the distribution
    mold = 0.0
    do j = 1,nmax


! set the radius
      rd = rad(j)
  
! find the local density in the disk
      rho_local  = exp(-rd**2/hbulge**2)
      rho_bulge(j) = rho_local

! find the mass in the spherical shell
      mnew = 4 * pi * rho_local * rd *rd * dr
      
      mass_bulge(j) = mnew + mold
      mold = mass_bulge(j)
    end do

! renormalize distribution
    factor = mbulge / mass_bulge(nmax)
    do j = 1,nmax
      mass_bulge(j) = mass_bulge(j) * factor
      rho_bulge(j)  = rho_bulge(j)  * factor
    end do

  
    dr = rad(2) - rad(1)      
   
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!111
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!111
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!111
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!111
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!111
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!111
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!111
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!111
    j = 1
    mass_total(j)=  (mass_halo(j) + mass_disk(j) + mass_bulge(j)) 
    r = rad(j)
    rho_total(j) = mass_total(j) /  (4.0d0/3.0d0 * pi * r * r * r)
    dr = rad(2) - rad(1)

    do j = 2,nmax
      r = rad(j)
      mass_total(j)=  (mass_halo(j) + mass_disk(j) + mass_bulge(j)) 

      dm = mass_total(j) - mass_total(j-1)
      rho_total(j) = dm / (4 * pi * r * r * dr)

    end do

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! find the velocity dispersion v_r**2

    masses = mass_total
    radius = rad
    density = rho_total


    do j = 1,nmax

      p = 0.0d0
      rr = radius(j)
      dr = radius(nmax) / nmax
      do jj = j,nmax
      
        m  = masses(jj)
        rh = density(jj)
        rr = rr + dr
        
        dp = rh * G * m / rr**2 * dr
        p = p + dp
      end do
      
      vr2(j) = 1/density(j) * p
      vr(j) = sqrt(vr2(j))
    end do


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! find the velocity dispersion v_r**2
    masses = mass_total
    radius = rad
    density = rho_total
    
    
    do j = 1,nmax

      p = 0.0d0
      rr = radius(j)
      dr = radius(nmax) / nmax
      do jj = j,nmax
      
      m  = masses(jj)
      rh = density(jj)
      rr = rr + dr
      
      dp = rh * G * m / rr**2 * dr
      p = p + dp
    end do
  
    vr2(j) = 1/density(j) * p
    vr(j) = sqrt(vr2(j))
  enddo



!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! find the accelerations felt by the particles and center of mass
    masses = mass_total
    radius = rad
    density = rho_total


    do j = 1,nmax
      rr = radius(j)
      m  = masses(j)
      acceleration(j) = G * m / rr**2
    end do


    acceleration_particle = acceleration
    nmerge = 50
    acc_merge = acceleration(nmerge)
    rad_merge = rad(nmerge)
    
    do j = 1, nmerge
      rr = radius(j)
      m  = masses(j)

! smoothed acceleration
      acc = G * m / (rr**2 + .1* (rad_merge -rr)) 
      acceleration_particle(j) = acc
      
    end do

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! rederive the masses from the new particle acceleration
    radius = rad
    dr = rad(2) - rad(1)

! find the accelerations felt by the particles and center of mass
    radius = rad
    
    do j = 1, nmax
      rr = radius(j)
      new_mass(j) = rr**2 * acceleration_particle(j) / G
      new_rho(j)  = new_mass(j) / (4 * pi * rr * rr * dr)
    end do


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! find the velocity dispersion v_r**2 using the new density and masses
    masses = new_mass
    radius = rad
    density = new_rho
    

    do j = 1, nmax

      p = 0.0d0
      rr = radius(j)
      dr = radius(nmax) / nmax
      do jj = j,nmax
      
      m  = masses(jj)
      rh = density(jj)
      rr = rr + dr
      
      dp = rh * G * m / rr**2 * dr
      p = p + dp
    end do
    
    new_vr2(j) = 1/density(j) * p
    new_vr(j) = sqrt(new_vr2(j))
    
  end do


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! extend the values to large rmax
do  j= nmax+1, ntotal
  mass_total(j) = mass_total(nmax)
  mass_halo(j) = mass_halo(nmax)
  mass_disk(j) = mass_disk(nmax)
  mass_bulge(j) = mass_bulge(nmax)
  new_mass(j) = new_mass(nmax)

!  rho_total(j) = 1e-3
!  new_rho(j) = new_rho(nmax)
  rho_total(j) = 0.0d0
  new_rho(j)   = 0.0d0

  vr(j)      = 1d-6
  vr2(j)     = 1d-6
  new_vr(j)  = 1d-6
  new_vr2(j) = 1d-6

  m = mass_total(nmax)
  rr = rad(nmax) + dr*(j - nmax)
  rad(j) = rr
  acc = G * m / rr**2  
  acceleration_particle(j) = acc
  acceleration(j) = acc

end do



!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! normalize to the unit mass
! SIMR: norm was always 7.13333; mass_normalization 1 uses this model's actual total instead
norm = 7.13333d0
if (mass_normalization == 1) norm = mass_total(nmax)

do  j= 1, ntotal
  mass_total(j)  = mass_total(j) / norm
  mass_halo(j)   = mass_halo(j)  / norm
  mass_disk(j)   = mass_disk(j)  / norm
  mass_bulge(j)  = mass_bulge(j) / norm
  new_mass(j)    = new_mass(j)   / norm

  rho_total(j)   = rho_total(j)  / norm
  new_rho(j)     = new_rho(j)    / norm
 
  vr(j)          = vr(j)      / norm
  vr2(j)         = vr2(j)     / norm
  new_vr(j)      = new_vr(j)  / norm
  new_vr2(j)     = new_vr2(j) / norm

  rad(j)         = rad(j) 

  acceleration_particle(j) = acceleration_particle(j) / norm
  acceleration(j)          = acceleration(j)  / norm

!!  write(11,*) rad(j), new_rho(j), new_mass(j),  new_vr(j)
end do



pscale = 1.0d0
edge_row = nmax   ! SIMR: all the mass is inside this row


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! SIMR: the local density and the Jeans sigma**2, in SPAM units (distance rad / rs_internal, G = 1), for
! a galaxy of mass 1. rho = (dM/dr) / (4 pi r**2), by central differences of new_mass, and
! rho sigma**2 = the integral from r to the edge of rho M / r**2 dr (isotropic Jeans equation, with
! no pressure at the edge), by the trapezoid rule. Both are 0 past the edge.
true_rho = 0.0d0
true_sigma2 = 0.0d0
drsp = (rad(2) - rad(1)) / rs_internal
do j = 1, nmax
  rsp = rad(j) / rs_internal
  if (j == 1) then
    dmdr = (new_mass(2) - new_mass(1)) / drsp
  else if (j == nmax) then
    dmdr = (new_mass(nmax) - new_mass(nmax - 1)) / drsp
  else
    dmdr = (new_mass(j + 1) - new_mass(j - 1)) / (2.0d0 * drsp)
  end if
  true_rho(j) = max(dmdr, 0.0d0) / (4.0d0 * pi * rsp * rsp)
end do
p = 0.0d0
do j = nmax - 1, 1, -1
  rsp = rad(j) / rs_internal
  p = p + 0.5d0 * (rad(j + 1) - rad(j)) / rs_internal * &
      ( true_rho(j) * new_mass(j) / rsp**2 + true_rho(j + 1) * new_mass(j + 1) / (rad(j + 1) / rs_internal)**2 )
  if (true_rho(j) > 0.0d0) true_sigma2(j) = p / true_rho(j)
end do



!% ! tabulate the right hand side of the dynamical friction formula
!% xmax = 10
!% x = 0.0d0
!% dx = xmax / j
!% do j = 1,j
!%   x = x + dx
!%   rhs(j) = erf(x) - 2.0*x / sqrt(pi) * exp(-x**2)
!%   xx(j) = x
!% end do




  end subroutine init_distribution



!
!     ----------------------------------------------------------------
!     ----------------------------------------------------------------
!
  integer (kind=4) function df_index(rin, rs)
!     
!
!     -----Description: interpolates the force for a given particle
!
!
!          on input:  
!
!          on output:
!          
!
!     ----------------------------------------------------------------
!
    implicit none
!
!     -----Variable declarations
!          ---------------------
!
    real (kind=8), intent(in) :: rin
    real (kind=8), intent(in) :: rs
    integer (kind=4) :: ival
    real (kind=8), parameter :: rmax_scale = 100.0d0

!
!     ----------------------------------------------------------------
!

    
!    ival = min(int(  (rin * rs_internal/ rmax_scale) * nnn + 1), nnn) 
    ival = min(int(  (rin * pscale * rs_internal/ rmax_scale) * nnn + 1), nnn) 
    df_index = ival

!!    print*,rin, pscale, rs_internal, rmax_scale, nnn, 'dddd'

    return

  end function df_index

!
!     ----------------------------------------------------------------
!     SIMR: the pull at distance rin from a galaxy of mass 1 whose size is scale times the unit
!     galaxy's, in SPAM units. With scale 1 and far_force_mode 0 this is exactly the original lookup,
!     acceleration_particle(df_index(rin)) * rs_internal**2.
!     ----------------------------------------------------------------
!
  real (kind=8) function df_force(rin, scale)

    implicit none
    real (kind=8), intent(in) :: rin
    real (kind=8), intent(in) :: scale
    real (kind=8) :: u, u_edge

!   the same point in the unit galaxy
    u = rin / scale

    if (df_past_edge(rin, scale)) then
!     past the edge all the mass is inside: the edge's force, falling as 1/r**2
      u_edge = edge_row * 100.0d0 / (rs_internal * nnn)
      df_force = acceleration_particle(edge_row) * rs_internal * rs_internal * (u_edge / u)**2 / (scale * scale)
    else
      df_force = acceleration_particle(df_index(u, scale)) * rs_internal * rs_internal / (scale * scale)
    end if

    return

  end function df_force

!
!     ----------------------------------------------------------------
!     SIMR: whether distance rin from a galaxy of the given size is past its edge AND the force there
!     falls as 1/r**2 (far_force_mode 1). Always false with far_force_mode 0, the original.
!     ----------------------------------------------------------------
!
  logical function df_past_edge(rin, scale)

    implicit none
    real (kind=8), intent(in) :: rin
    real (kind=8), intent(in) :: scale

!   edge_row * 100 / (rs_internal * nnn) is the distance at which df_index reaches the edge row
    df_past_edge = far_force_mode == 1 .and. rin / scale > edge_row * 100.0d0 / (rs_internal * nnn)

    return

  end function df_past_edge

!
!     ----------------------------------------------------------------
!     SIMR: what dynamical friction reads from a galaxy's tables at distance rin: sigma and rho, as
!     the original rescaled them, for a galaxy of the given size (a density falls as 1/scale**3 and a
!     squared speed as 1/scale when a mass is stretched by scale).
!     ----------------------------------------------------------------
!
  subroutine df_friction(rin, scale, sigma, rho)

    implicit none
    real (kind=8), intent(in) :: rin
    real (kind=8), intent(in) :: scale
    real (kind=8), intent(out) :: sigma, rho
    integer (kind=4) :: ival

    ival = df_index(rin / scale, scale)
    sigma = new_vr2(ival) * rs_internal * rs_internal / scale
    rho   = new_rho(ival) * ( rs_internal * rs_internal * rs_internal ) / (scale * scale * scale)

    return

  end subroutine df_friction

!
!     ----------------------------------------------------------------
!     SIMR: the local density and Jeans sigma**2 at distance rin from the center of a galaxy of mass 1
!     whose size is scale times the unit galaxy's (rho falls as 1/scale**3, sigma**2 as 1/scale).
!     Both are 0 past its edge. Multiply both by the galaxy's mass.
!     ----------------------------------------------------------------
!
  subroutine chandra_terms(rin, scale, sigma2, rho)

    implicit none
    real (kind=8), intent(in) :: rin
    real (kind=8), intent(in) :: scale
    real (kind=8), intent(out) :: sigma2, rho
    integer (kind=4) :: ival

    ival = df_index(rin / scale, scale)
    sigma2 = true_sigma2(ival) / scale
    rho    = true_rho(ival) / (scale * scale * scale)

    return

  end subroutine chandra_terms

!
!     ----------------------------------------------------------------
!     SIMR: Chandrasekhar's dynamical friction, with G = 1, for a body of mass m moving at speed v
!     through a halo of local density rho and velocity dispersion sigma**2 (isotropic Maxwellian):
!         4 pi ln_lambda m rho / v**2 * [erf(X) - 2X/sqrt(pi) exp(-X**2)],   X = v / sqrt(2 sigma**2)
!     The size of the deceleration; it points against the body's velocity relative to the halo.
!     ----------------------------------------------------------------
!
  real (kind=8) function chandra_rate(v, m, rho, sigma2)

    implicit none
    real (kind=8), intent(in) :: v, m, rho, sigma2
    real (kind=8) :: x, b

    chandra_rate = 0.0d0
    if (rho <= 0.0d0 .or. v <= 0.0d0) return
    if (sigma2 > 0.0d0) then
      x = v / sqrt(2.0d0 * sigma2)
      b = erf(x) - 2.0d0 * x / sqrt(pi) * exp(-x * x)
    else
      b = 1.0d0   ! a cold halo: every halo particle is slower than the body
    end if
    chandra_rate = 4.0d0 * pi * ln_lambda * m * rho * b / (v * v)

    return

  end function chandra_rate

!
!     ----------------------------------------------------------------
!     SIMR: friction_mode 1. At distance r between the centers and relative speed v, the deceleration of
!     each galaxy by the other's halo: drag2 for the secondary in the primary's halo, drag1 for the
!     primary in the secondary's halo. Each halo is the unit galaxy at that galaxy's mass and size, so
!     each term ends at its own galaxy's edge. The relative orbit slows by drag1 + drag2.
!     ----------------------------------------------------------------
!
  subroutine chandra_drag(r, v, mass1, mass2, drag1, drag2)

    implicit none
    real (kind=8), intent(in) :: r, v, mass1, mass2
    real (kind=8), intent(out) :: drag1, drag2
    real (kind=8) :: sigma2, rho

    call chandra_terms(r, size_scale1, sigma2, rho)
    drag2 = chandra_rate(v, mass2, mass1 * rho, mass1 * sigma2)
    call chandra_terms(r, size_scale2, sigma2, rho)
    drag1 = chandra_rate(v, mass1, mass2 * rho, mass2 * sigma2)

    return

  end subroutine chandra_drag

!
!     ----------------------------------------------------------------
!     SIMR: the friction of friction_mode 1 to 3 at distance r between the centers and relative speed v:
!     drag1 slows the primary, drag2 the secondary, and the relative orbit slows by drag1 + drag2.
!     ----------------------------------------------------------------
!
  subroutine friction_drag(r, v, mass1, mass2, drag1, drag2)

    implicit none
    real (kind=8), intent(in) :: r, v, mass1, mass2
    real (kind=8), intent(out) :: drag1, drag2

    select case (friction_mode)
    case (2)
      call overlap_drag(r, v, mass1, mass2, drag1, drag2)
    case (3)
!     Wallin's intent: the secondary in the primary's halo only
      call chandra_drag(r, v, mass1, mass2, drag1, drag2)
      drag1 = 0.0d0
    case default
      call chandra_drag(r, v, mass1, mass2, drag1, drag2)
    end select

    return

  end subroutine friction_drag

!
!     ----------------------------------------------------------------
!     SIMR: friction_mode 2. Chandrasekhar's formula with each galaxy's m rho, the moving mass times the
!     halo density at its center, replaced by the halo density averaged over the moving galaxy's mass:
!     both become the overlap O(r) = m1 m2 ov_o(r), so the two terms differ only in their sigma**2, each
!     halo's weighted by the overlap. O is largest at r = 0 and 0 once the galaxies no longer overlap.
!     ----------------------------------------------------------------
!
  subroutine overlap_drag(r, v, mass1, mass2, drag1, drag2)

    implicit none
    real (kind=8), intent(in) :: r, v, mass1, mass2
    real (kind=8), intent(out) :: drag1, drag2
    real (kind=8) :: o, s1, s2

    call overlap_terms(r, o, s1, s2)
    drag2 = chandra_rate(v, 1.0d0, mass1 * mass2 * o, mass1 * s1)
    drag1 = chandra_rate(v, 1.0d0, mass1 * mass2 * o, mass2 * s2)

    return

  end subroutine overlap_drag

!
!     ----------------------------------------------------------------
!     SIMR: the overlap tables at distance r, for galaxies of mass 1 (linear between points, 0 past the
!     edges' sum), built first if the sizes or the mass model changed. Needs init_distribution's tables.
!     ----------------------------------------------------------------
!
  subroutine overlap_terms(r, o, s1, s2)

    implicit none
    real (kind=8), intent(in) :: r
    real (kind=8), intent(out) :: o, s1, s2
    real (kind=8) :: u, f
    integer (kind=4) :: i

    call init_overlap(size_scale1, size_scale2)
    o = 0.0d0
    s1 = 0.0d0
    s2 = 0.0d0
    if (r >= ov_edge) return
    u = r / ov_dr
    i = min(int(u) + 1, n_ov - 1)
    f = u - (i - 1)
    o  = ov_o(i)  + f * (ov_o(i + 1)  - ov_o(i))
    s1 = ov_s1(i) + f * (ov_s1(i + 1) - ov_s1(i))
    s2 = ov_s2(i) + f * (ov_s2(i + 1) - ov_s2(i))

    return

  end subroutine overlap_terms

!
!     ----------------------------------------------------------------
!     SIMR: build the overlap tables for galaxies of sizes scale1 and scale2, unless they were built for
!     these sizes and the current mass model already. For a spherical f, its average over a sphere of
!     radius a centered at distance r is (Q(r + a) - Q(|r - a|)) / (2 r a), with Q(s) the integral of
!     f(s') s' ds' from 0 to s; galaxy B is a stack of such spheres, so the integral of f_A g_B over all
!     space is a sum over B's rows. f_A is rho or rho sigma**2 (the pressure); g_B is rho.
!     ----------------------------------------------------------------
!
  subroutine init_overlap(scale1, scale2)

    implicit none
    real (kind=8), intent(in) :: scale1, scale2
    real (kind=8), dimension(9) :: key
    real (kind=8), dimension(0:2000) :: xu, qrho, qp
    real (kind=8), dimension(n_ov) :: p12, p21
    integer (kind=4) :: j, i
    real (kind=8) :: r

    key = (/ scale1, scale2, mm_lnl, mm_rchalo, mm_mhalo, mm_mbulge, mm_hbulge, mm_hdisk, &
             dble(mass_normalization) /)
    if (all(key == ov_key)) return

!   the unit galaxy's cumulative tables: row j's value is at its far end, x = j / 1000, and the center
!   takes the first row's
    xu(0) = 0.0d0
    qrho(0) = 0.0d0
    qp(0) = 0.0d0
    do j = 1, 2000
      xu(j) = j * 1.0d-3
      qrho(j) = qrho(j - 1) + 0.5d0 * 1.0d-3 * (unit_value(true_rho, j) * xu(j) &
                + unit_value(true_rho, j - 1) * xu(j - 1))
      qp(j) = qp(j - 1) + 0.5d0 * 1.0d-3 * (unit_pressure(j) * xu(j) + unit_pressure(j - 1) * xu(j - 1))
    end do

    ov_edge = 2.0d0 * (scale1 + scale2)
    ov_dr = ov_edge / (n_ov - 1)
    do i = 1, n_ov
      r = (i - 1) * ov_dr
      ov_o(i) = shell_sum(r, qrho, .true., scale1, 3, scale2)
      p12(i) = shell_sum(r, qp, .false., scale1, 4, scale2)
      p21(i) = shell_sum(r, qp, .false., scale2, 4, scale1)
    end do
    do i = 1, n_ov
      if (ov_o(i) > 0.0d0) then
        ov_s1(i) = p12(i) / ov_o(i)
        ov_s2(i) = p21(i) / ov_o(i)
      else
        ov_s1(i) = 0.0d0
        ov_s2(i) = 0.0d0
      end if
    end do
    ov_key = key

    return

  contains

!   a unit table's value at x = j / 1000 (the first row's at the center)
    real (kind=8) function unit_value(table, j)
      real (kind=8), dimension(nnn), intent(in) :: table
      integer (kind=4), intent(in) :: j
      unit_value = table(max(j, 1))
    end function unit_value

    real (kind=8) function unit_pressure(j)
      integer (kind=4), intent(in) :: j
      unit_pressure = true_rho(max(j, 1)) * true_sigma2(max(j, 1))
    end function unit_pressure

!   Q of galaxy A (size sa, unit table q) at distance s: Q_unit(s / sa) / sa**(pa - 2), constant past the edge
    real (kind=8) function q_at(q, s, sa, pa)
      real (kind=8), dimension(0:2000), intent(in) :: q
      real (kind=8), intent(in) :: s, sa
      integer (kind=4), intent(in) :: pa
      real (kind=8) :: u
      integer (kind=4) :: k
      u = s / sa * 1000.0d0
      if (u >= 2000.0d0) then
        q_at = q(2000)
      else
        k = int(u)
        q_at = q(k) + (u - k) * (q(k + 1) - q(k))
      end if
      q_at = q_at / sa**(pa - 2)
    end function q_at

!   f_A itself at distance s (for r = 0, where the shell average is f_A(a)), 0 past the edge
    real (kind=8) function f_at(is_rho, s, sa, pa)
      logical, intent(in) :: is_rho
      real (kind=8), intent(in) :: s, sa
      integer (kind=4), intent(in) :: pa
      real (kind=8) :: u, f0, f1
      integer (kind=4) :: k
      u = s / sa * 1000.0d0
      f_at = 0.0d0
      if (u >= 2000.0d0) return
      k = int(u)
      if (is_rho) then
        f0 = unit_value(true_rho, k)
        f1 = unit_value(true_rho, k + 1)
      else
        f0 = unit_pressure(k)
        f1 = unit_pressure(k + 1)
      end if
      f_at = (f0 + (u - k) * (f1 - f0)) / sa**pa
    end function f_at

!   the integral of f_A g_B over all space with the centers r apart: a sum over B's rows, B's density
!   at each row's middle
    real (kind=8) function shell_sum(r, q, is_rho, sa, pa, sb)
      real (kind=8), intent(in) :: r, sa, sb
      real (kind=8), dimension(0:2000), intent(in) :: q
      logical, intent(in) :: is_rho
      integer (kind=4), intent(in) :: pa
      real (kind=8) :: a, w, avg
      integer (kind=4) :: k
      shell_sum = 0.0d0
      do k = 1, 2000
        a = (k - 0.5d0) * 1.0d-3 * sb
        if (k == 1) then
          w = true_rho(1)
        else
          w = 0.5d0 * (true_rho(k - 1) + true_rho(k))
        end if
        w = 4.0d0 * pi * a * a * w / (sb * sb * sb) * 1.0d-3 * sb
        if (w == 0.0d0) cycle
        if (r == 0.0d0) then
          avg = f_at(is_rho, a, sa, pa)
        else
          avg = (q_at(q, r + a, sa, pa) - q_at(q, abs(r - a), sa, pa)) / (2.0d0 * r * a)
        end if
        shell_sum = shell_sum + w * avg
      end do
    end function shell_sum

  end subroutine init_overlap






  




end module df_module


