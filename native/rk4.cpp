#include <cmath>

namespace {
void rotor_rhs(
    const double* state,
    const double* parameters,
    double time,
    double* derivative
) {
    const double speed = parameters[0];
    const double damping = parameters[1];
    const double eccentricity = parameters[2];
    const double displacement = state[0];
    const double velocity = state[1];
    const double temperature = state[2];
    derivative[0] = velocity;
    derivative[1] =
        -14.0 * 14.0 * displacement - damping * velocity
        + eccentricity * speed * speed * std::cos(speed * time)
        - 18.0 * displacement * displacement * displacement;
    derivative[2] = 0.018 * velocity * velocity + 0.0004 * speed
        - 0.05 * (temperature - 300.0);
}
}

extern "C" void rk4_rotor_step(
    const double* state,
    const double* parameters,
    double time,
    double step,
    double* output
) {
    double k1[3];
    double k2[3];
    double k3[3];
    double k4[3];
    double temporary[3];
    rotor_rhs(state, parameters, time, k1);
    for (int index = 0; index < 3; ++index) {
        temporary[index] = state[index] + 0.5 * step * k1[index];
    }
    rotor_rhs(temporary, parameters, time + 0.5 * step, k2);
    for (int index = 0; index < 3; ++index) {
        temporary[index] = state[index] + 0.5 * step * k2[index];
    }
    rotor_rhs(temporary, parameters, time + 0.5 * step, k3);
    for (int index = 0; index < 3; ++index) {
        temporary[index] = state[index] + step * k3[index];
    }
    rotor_rhs(temporary, parameters, time + step, k4);
    for (int index = 0; index < 3; ++index) {
        output[index] = state[index] + step * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index]) / 6.0;
    }
}
