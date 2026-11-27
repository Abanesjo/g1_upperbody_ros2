#include "g1_bridge/gravity_compensation.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

constexpr char TEST_URDF[] = G1_BRIDGE_TEST_URDF;

TEST(GravityCompensation, ComputesPendulumHoldingTorque) {
  g1_bridge::GravityCompensation gravity(TEST_URDF, {"shoulder_joint"});

  const auto torque = gravity.Compute({1.0, 0.0, 0.0, 0.0}, {0.0});

  ASSERT_EQ(torque.size(), 1U);
  EXPECT_NEAR(torque[0], -9.81, 1e-9);
}

TEST(GravityCompensation, UsesBaseOrientationAndNormalizesQuaternion) {
  g1_bridge::GravityCompensation gravity(TEST_URDF, {"shoulder_joint"});
  constexpr double base_pitch = 0.4;
  constexpr double joint_angle = 0.1;
  const double half_pitch = base_pitch / 2.0;

  const auto torque = gravity.Compute(
      {2.0 * std::cos(half_pitch), 0.0,
       2.0 * std::sin(half_pitch), 0.0},
      {joint_angle});

  EXPECT_NEAR(torque[0], -9.81 * std::cos(base_pitch + joint_angle), 1e-9);
}

TEST(GravityCompensation, ComputesCentrifugalTorqueWithBaseAngularVelocity) {
  g1_bridge::GravityCompensation gravity(TEST_URDF, {"shoulder_joint"});
  constexpr double q = M_PI / 4.0;
  constexpr double omega_z = 2.0;

  // Mass m=1 at r=1 along +x tilted by q about +y experiences centrifugal
  // torque -m * omega_z^2 * sin(q) * cos(q) about +y, so holding torque is
  // -m * g * cos(q) + m * omega_z^2 * sin(q) * cos(q).
  const auto torque =
      gravity.Compute({1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, omega_z}, {q}, {0.0});
  const double expected =
      -9.81 * std::cos(q) + omega_z * omega_z * std::sin(q) * std::cos(q);

  ASSERT_EQ(torque.size(), 1U);
  EXPECT_NEAR(torque[0], expected, 1e-9);
}

TEST(GravityCompensation, RejectsInvalidState) {
  g1_bridge::GravityCompensation gravity(TEST_URDF, {"shoulder_joint"});

  EXPECT_THROW(gravity.Compute({0.0, 0.0, 0.0, 0.0}, {0.0}),
               std::invalid_argument);
  EXPECT_THROW(gravity.Compute({1.0, 0.0, 0.0, 0.0}, {}),
               std::invalid_argument);
  EXPECT_THROW(gravity.Compute({1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0}, {}),
               std::invalid_argument);
  EXPECT_THROW(gravity.Compute({1.0, 0.0, 0.0, 0.0},
                               {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0},
                               {0.0}, {0.0}),
               std::invalid_argument);
}

}  // namespace
