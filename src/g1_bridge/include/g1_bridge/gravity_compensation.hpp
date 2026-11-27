#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace g1_bridge {

// Computes model inverse-dynamics bias torques (gravity or gravity + Coriolis)
// in the caller-provided joint order, hiding Pinocchio details from callers.
class GravityCompensation {
 public:
  GravityCompensation(const std::string &urdf_path,
                      const std::vector<std::string> &joint_names);
  ~GravityCompensation();

  GravityCompensation(GravityCompensation &&) noexcept;
  GravityCompensation &operator=(GravityCompensation &&) noexcept;

  GravityCompensation(const GravityCompensation &) = delete;
  GravityCompensation &operator=(const GravityCompensation &) = delete;

  // Static gravity g(q).
  const std::vector<double> &Compute(
      const std::array<double, 4> &base_orientation_wxyz,
      const std::vector<double> &joint_positions);

  // Gravity + Coriolis/centrifugal g(q) + C(q, v)v (base_angular_velocity in
  // the pelvis body frame).
  const std::vector<double> &Compute(
      const std::array<double, 4> &base_orientation_wxyz,
      const std::array<double, 3> &base_angular_velocity,
      const std::vector<double> &joint_positions,
      const std::vector<double> &joint_velocities);

  std::size_t joint_count() const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace g1_bridge
