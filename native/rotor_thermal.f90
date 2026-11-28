subroutine rotor_thermal_rate(velocity, speed, temperature, rate) bind(C, name="rotor_thermal_rate")
  use iso_c_binding, only: c_double
  implicit none
  real(c_double), value :: velocity, speed, temperature
  real(c_double), intent(out) :: rate

  rate = 0.018d0 * velocity * velocity + 0.0004d0 * speed &
       - 0.05d0 * (temperature - 300.0d0)
end subroutine rotor_thermal_rate
