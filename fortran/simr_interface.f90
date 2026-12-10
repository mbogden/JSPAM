! Calls SPAM from Python. Added for the SIMR project; not part of the original JSPAM.
! Uses the original modules unchanged and sets up a run the same way basic_run does when it's given
! a model string, without reading the command line or writing the particle output file.
module simr_interface

  use parameters_module
  use init_module
  use integrator

  implicit none

contains

  ! How many integers the compiler's random number generator needs for a seed.
  subroutine seed_size(nseed)
    integer, intent(out) :: nseed
    call RANDOM_SEED(size=nseed)
  end subroutine seed_size

  ! Set the generator's seed, so the disk particles start the same way every run.
  subroutine set_seed(values, nseed)
    integer, intent(in) :: nseed
    integer, dimension(nseed), intent(in) :: values
    call RANDOM_SEED(put=values)
  end subroutine set_seed

  ! Seed the generator from the operating system, so every run differs (the original behavior).
  subroutine seed_from_system()
    call RANDOM_SEED()
  end subroutine seed_from_system

  ! Set the mass model used by every run after this, until it's set again (Wallin's until then).
  ! values, in order: lnl, r_scale (rchalo), m_halo, m_bulge, h_bulge, h_disk.
  ! normalization 0: divide by Wallin's fixed 7.13333. 1: divide by this model's actual total mass.
  subroutine set_mass_model(values, normalization)
    real (kind=8), dimension(6), intent(in) :: values
    integer, intent(in) :: normalization
    mm_lnl = values(1)
    mm_rchalo = values(2)
    mm_mhalo = values(3)
    mm_mbulge = values(4)
    mm_hbulge = values(5)
    mm_hdisk = values(6)
    mass_normalization = normalization
  end subroutine set_mass_model

  ! Set each galaxy's size and the force past its edge, for every run after this until set again.
  ! scale1, scale2: the primary's and secondary's size as a multiple of the unit galaxy's (1: the original).
  ! far_force 0: the table, capped at its last row, so the force stops falling at r = 10 (the original).
  ! 1: the force falls as 1/r**2 past each galaxy's edge.
  subroutine set_galaxy_sizes(scale1, scale2, far_force)
    real (kind=8), intent(in) :: scale1, scale2
    integer, intent(in) :: far_force
    size_scale1 = scale1
    size_scale2 = scale2
    far_force_mode = far_force
  end subroutine set_galaxy_sizes

  ! Set dynamical friction's form, for every run after this until set again.
  ! mode 0: Wallin's (the original), whose strength is lnl from set_mass_model; coulomb_log is unused.
  ! 1: Chandrasekhar's standard formula with ln(Lambda) = coulomb_log, each galaxy slowed by the other's
  ! halo, from the local density and Jeans dispersion tables; lnl is unused.
  ! 2: the same, with each density averaged over the other galaxy's body (the overlap of the two).
  ! 3: Wallin's intent, mode 1's secondary term alone.
  subroutine set_friction(mode, coulomb_log)
    integer, intent(in) :: mode
    real (kind=8), intent(in) :: coulomb_log
    friction_mode = mode
    ln_lambda = coulomb_log
  end subroutine set_friction

  ! Points in the overlap tables (df_module's n_ov).
  subroutine overlap_profile_size(npts)
    integer, intent(out) :: npts
    npts = n_ov
  end subroutine overlap_profile_size

  ! The overlap tables friction 2 reads, for galaxies of mass 1 and sizes scale1, scale2 (multiples of
  ! the unit galaxy's), from the current mass model: radius, the distance between the centers (SPAM
  ! units), from 0 to the edges' sum; overlap, the integral of rho1 rho2 over all space; sigma2_1 and
  ! sigma2_2, each halo's sigma**2 weighted by the overlap (0 where the overlap is).
  subroutine overlap_profile(npts, scale1, scale2, radius, overlap, sigma2_1, sigma2_2)
    integer, intent(in) :: npts
    real (kind=8), intent(in) :: scale1, scale2
    real (kind=8), dimension(npts), intent(out) :: radius, overlap, sigma2_1, sigma2_2
    integer :: i
    call INIT_DISTRIBUTION
    call init_overlap(scale1, scale2)
    do i = 1, npts
      radius(i) = (i - 1) * ov_dr
    end do
    overlap = ov_o(1:npts)
    sigma2_1 = ov_s1(1:npts)
    sigma2_2 = ov_s2(1:npts)
  end subroutine overlap_profile

  ! Set how both disks' particles are spread, for every run after this until set again: their surface
  ! density falls as 1/r**power between the disk's inner and outer radius. 1: the original, 1/r. 0: uniform.
  subroutine set_disk_power(power)
    real (kind=8), intent(in) :: power
    disk_power = power
  end subroutine set_disk_power

  ! The pull at each distance r from a galaxy of mass 1 and the given size, as the integrator computes it
  ! from the current mass model and far-force setting (set_mass_model, set_galaxy_sizes).
  subroutine unit_force(nr, r, scale, force)
    integer, intent(in) :: nr
    real (kind=8), dimension(nr), intent(in) :: r
    real (kind=8), intent(in) :: scale
    real (kind=8), dimension(nr), intent(out) :: force
    integer :: j
    call INIT_DISTRIBUTION
    do j = 1, nr
      force(j) = df_force(r(j), scale)
    end do
  end subroutine unit_force

  ! Rows in the unit galaxy's tables (df_module's nnn).
  subroutine mass_profile_size(nrows)
    integer, intent(out) :: nrows
    nrows = nnn
  end subroutine mass_profile_size

  ! Build the unit galaxy from the current mass model and return its tables, row by row, as the
  ! integrator reads them: radius is the distance (SPAM units) at which df_index picks each row, and
  ! force is what a particle feels there. Masses are enclosed, for a galaxy of mass 1 in the 22
  ! parameters. With r_scale other than 10, the rows no longer match the table's own radii (Wallin's).
  ! rho and sigma2 are the local density and Jeans sigma**2 the "chandrasekhar" friction reads (SPAM units).
  subroutine mass_profile(nrows, radius, m_halo, m_disk, m_bulge, m_total, force, rho, sigma2)
    integer, intent(in) :: nrows
    real (kind=8), dimension(nrows), intent(out) :: radius, m_halo, m_disk, m_bulge, m_total, force
    real (kind=8), dimension(nrows), intent(out) :: rho, sigma2
    integer :: j
    call INIT_DISTRIBUTION
    ! df_index: row = int(r * rs_internal / 100 * nnn) + 1, so row j starts at this distance
    do j = 1, nrows
      radius(j) = (j - 1) * 100.0d0 / (rs_internal * nnn)
    end do
    m_halo = mass_halo(1:nrows)
    m_disk = mass_disk(1:nrows)
    m_bulge = mass_bulge(1:nrows)
    m_total = mass_total(1:nrows)
    force = acceleration_particle(1:nrows) * rs_internal * rs_internal
    rho = true_rho(1:nrows)
    sigma2 = true_sigma2(1:nrows)
  end subroutine mass_profile

  ! Run one collision and return every particle at the end.
  ! Call set_seed or seed_from_system first: this doesn't seed the generator itself.
  subroutine run_collision(collision_param, potential, npts1, npts2, heat_1, heat_2, heat_mode, final_state)

    real (kind=8), dimension(22), intent(in) :: collision_param
    integer, intent(in) :: potential, npts1, npts2, heat_mode
    real (kind=8), intent(in) :: heat_1, heat_2
    real (kind=8), dimension(npts1+npts2+1,6), intent(out) :: final_state

    integer (kind=4) :: nstep_local, i

    call setup_run(collision_param, potential, npts1, npts2, heat_1, heat_2, heat_mode)

    nstep_local = int((tend - tstart) / h) + 2
    do i = 1, nstep_local
      call TAKE_A_STEP
    enddo

    final_state = x0
    call end_run

  end subroutine run_collision

  ! Run one collision and return every particle at several moments of the same run.
  ! snap_steps: how many steps have been taken at each moment, in increasing order (0 is the start, before
  ! any step). The run stops after the last of them, which may be more steps than a full run's: stepping
  ! simply carries on past the model's "now". states(k,:,:) is the state after snap_steps(k) steps
  ! and times(k) is SPAM's time then. Stepping is the same as run_collision's, so the state after a full
  ! run's steps is run_collision's result exactly.
  ! Call set_seed or seed_from_system first: this doesn't seed the generator itself.
  subroutine run_snapshots(collision_param, potential, npts1, npts2, heat_1, heat_2, heat_mode, &
       nsnap, snap_steps, states, times)

    real (kind=8), dimension(22), intent(in) :: collision_param
    integer, intent(in) :: potential, npts1, npts2, heat_mode, nsnap
    real (kind=8), intent(in) :: heat_1, heat_2
    integer, dimension(nsnap), intent(in) :: snap_steps
    real (kind=8), dimension(nsnap,npts1+npts2+1,6), intent(out) :: states
    real (kind=8), dimension(nsnap), intent(out) :: times

    integer (kind=4) :: i, k

    call setup_run(collision_param, potential, npts1, npts2, heat_1, heat_2, heat_mode)

    i = 0
    do k = 1, nsnap
      do while (i < snap_steps(k))
        call TAKE_A_STEP
        i = i + 1
      enddo
      states(k,:,:) = x0
      times(k) = time
    enddo

    call end_run

  end subroutine run_snapshots

  ! Set up one collision and return every particle at the start, before any step is taken.
  ! The same inputs and seed give exactly the starting state run_collision steps from.
  subroutine initial_state(collision_param, potential, npts1, npts2, heat_1, heat_2, heat_mode, start_state)

    real (kind=8), dimension(22), intent(in) :: collision_param
    integer, intent(in) :: potential, npts1, npts2, heat_mode
    real (kind=8), intent(in) :: heat_1, heat_2
    real (kind=8), dimension(npts1+npts2+1,6), intent(out) :: start_state

    call setup_run(collision_param, potential, npts1, npts2, heat_1, heat_2, heat_mode)
    start_state = x0
    call end_run

  end subroutine initial_state

  ! Start every run after this at t_start (use = 1), or let SPAM's search choose (use = 0, the original).
  subroutine set_start_time(t_start, use)
    real (kind=8), intent(in) :: t_start
    integer, intent(in) :: use
    start_override = t_start
    use_start_override = (use == 1)
  end subroutine set_start_time

  ! The path SPAM's start-time search integrates: the secondary's center from now (t = 0) back to t = -30,
  ! one row per step (x, y, z, vx, vy, vz, t). Rows past nrows are unused. Ignores set_start_time.
  subroutine search_orbit(collision_param, potential, nmax, path, nrows)

    real (kind=8), dimension(22), intent(in) :: collision_param
    integer, intent(in) :: potential, nmax
    real (kind=8), dimension(nmax,7), intent(out) :: path
    integer, intent(out) :: nrows

    logical :: saved_use

    saved_use = use_start_override
    use_start_override = .false.
    call setup_run(collision_param, potential, 0, 0, 0.0d0, 0.0d0, 0)
    use_start_override = saved_use
    nrows = min(search_path_rows, nmax)
    path = 0.0d0
    path(1:nrows,:) = search_path(1:nrows,:)
    call end_run

  end subroutine search_orbit

  ! When a run starts and how many steps it takes, plus what the start-time search found. Only the two
  ! centers are set up (no particles), and nothing is stepped.
  ! search: getTStart's start time (before the -12 and near-0 overrides), the closest approach's distance,
  ! speed and time. start_fallback is 1 when an override replaced the start with -5.
  subroutine get_timing(collision_param, potential, t_start, n_steps, start_fallback, search)

    real (kind=8), dimension(22), intent(in) :: collision_param
    integer, intent(in) :: potential
    real (kind=8), intent(out) :: t_start
    integer, intent(out) :: n_steps, start_fallback
    real (kind=8), dimension(4), intent(out) :: search

    call setup_run(collision_param, potential, 0, 0, 0.0d0, 0.0d0, 0)
    t_start = tstart
    n_steps = int((tend - tstart) / h) + 2   ! the same count run_collision steps
    start_fallback = 0
    if (tstart_fallback) start_fallback = 1
    search = tstart_search
    call end_run

  end subroutine get_timing

  ! The secondary galaxy's center at the start and after each of n_steps steps.
  ! Each row is x, y, z, vx, vy, vz, t. No particles, so no random numbers are used.
  subroutine run_orbit(collision_param, potential, n_steps, orbit)

    real (kind=8), dimension(22), intent(in) :: collision_param
    integer, intent(in) :: potential, n_steps
    real (kind=8), dimension(n_steps+1,7), intent(out) :: orbit

    integer :: step

    call setup_run(collision_param, potential, 0, 0, 0.0d0, 0.0d0, 0)
    ! The secondary's center is x0's last row, x0(n,:): placing it (perturber_position_vec) did n = n + 1
    orbit(1,1:6) = x0(n,1:6)
    orbit(1,7) = time
    do step = 1, n_steps
      call TAKE_A_STEP
      orbit(step+1,1:6) = x0(n,1:6)
      orbit(step+1,7) = time
    enddo
    call end_run

  end subroutine run_orbit

  ! Shared by run_collision and initial_state: sets SPAM's module variables the way basic_run does for a
  ! model string, then places both galaxies' particles at the start time.
  subroutine setup_run(collision_param, potential, npts1, npts2, heat_1, heat_2, heat_mode)

    real (kind=8), dimension(22), intent(in) :: collision_param
    integer, intent(in) :: potential, npts1, npts2, heat_mode
    real (kind=8), intent(in) :: heat_1, heat_2

    call STANDARD_GALAXY1(mass1, epsilon1, rin1, rout1, rscale1, theta1, phi1, opt1, heat1)
    call STANDARD_GALAXY2(mass2, epsilon2, rin2, rout2, rscale2, theta2, phi2, opt2, heat2)
    call TEST_COLLISION(n, n1, n2, time, inclination_degree, omega_degree, &
         rmin, velocity_factor, h, nstep, nout)

    ! Same order as parse_state_info_string
    sec_vec = collision_param(1:6)
    mass1 = collision_param(7)
    mass2 = collision_param(8)
    rout1 = collision_param(9)
    rout2 = collision_param(10)
    phi1 = collision_param(11)
    phi2 = collision_param(12)
    theta1 = collision_param(13)
    theta2 = collision_param(14)
    epsilon1 = collision_param(15)
    epsilon2 = collision_param(16)
    rscale1 = collision_param(17:19)
    rscale2 = collision_param(20:22)
    use_sec_vec = .true.

    ! Random motion added to each disk's particles. STANDARD_GALAXY1/2 set both to 0.
    heat1 = heat_1
    heat2 = heat_2
    ! heat_mode 0: Wallin's kicks, in [0, heat). 1: centered, in [-heat/2, heat/2), so no drift.
    if (heat_mode == 1) then
      heat_offset = 0.5d0
    else
      heat_offset = 0.0d0
    end if

    ! Same values as custom_collision uses for a model string
    potential_type = potential
    h = hbase
    tstart = -5
    tend = 0
    time = -5
    tIsSet = .false.
    tstart_search = 0.0d0
    tstart_fallback = .false.
    if (use_start_override) then   ! start at a given time instead of searching for one
      tstart = start_override
      time = start_override
      tIsSet = .true.
    end if

    n1 = npts1
    n2 = npts2
    n = n1 + n2
    eps1 = epsilon1*epsilon1
    eps2 = epsilon2*epsilon2

    allocate(x0(n+1,6))
    allocate(xout(n+1,6))
    allocate(projected(n+1,3))

    call CREATE_COLLISION
    call INIT_RKVAR(x0, mass1, mass2, epsilon1, epsilon2, theta1, phi1, &
         theta2, phi2, rscale1, rscale2, rout1, rout2, n, n1, n2)

  end subroutine setup_run

  ! Free what setup_run allocated, so the next run in the same process can start.
  subroutine end_run()

    ! DEALLOCATE_RKVAR doesn't free these, which would stop a second run in the same process
    deallocate(ival11, ival22, ivaln, df_force11, df_force22, df_forcen, c3n)
    call DEALLOCATE_RKVAR
    deallocate(x0)
    deallocate(xout)
    deallocate(projected)

  end subroutine end_run

end module simr_interface
