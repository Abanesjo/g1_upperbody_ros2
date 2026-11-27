#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "onnxruntime_cxx_api.h"

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "std_msgs/msg/string.hpp"

static constexpr int NUM_MOTOR = 29;
static constexpr int NUM_ACTION = 29;  // policy model output dimension
static constexpr int NUM_UPPER_BODY_CMD = 17;  // MJLab upper-body command targets
static constexpr int OBS_DIM = 115;  // 3+3+3+2+29+29+29+17
static constexpr int GRU_HIDDEN_DIM = 256;

enum class PolicyType {
    kMlp,
    kGruMlp,
};

static PolicyType PolicyTypeFromString(const std::string& policy_type) {
    if (policy_type == "mlp" || policy_type == "MLP") {
        return PolicyType::kMlp;
    }
    if (policy_type == "gru_mlp" || policy_type == "GRU_MLP" ||
        policy_type == "gru" || policy_type == "GRU") {
        return PolicyType::kGruMlp;
    }
    throw std::runtime_error(
        "policy_type must be 'mlp', 'gru', or 'gru_mlp', got '" + policy_type + "'");
}

static std::string HandTypeFromString(const std::string& hand_type) {
    if (hand_type == "default" || hand_type == "DEFAULT") {
        return "default";
    }
    if (hand_type == "inspire" || hand_type == "INSPIRE") {
        return "inspire";
    }
    throw std::runtime_error(
        "hand_type must be 'default' or 'inspire' for g1_rl_deploy_node, got '" + hand_type + "'");
}

static const char* PolicyTypeName(PolicyType policy_type) {
    switch (policy_type) {
        case PolicyType::kMlp:
            return "mlp";
        case PolicyType::kGruMlp:
            return "gru_mlp";
    }
    return "unknown";
}

// All 29 joint names in motor index order
static const std::array<std::string, NUM_MOTOR> JOINT_NAMES = {
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
};

// Upper body command target order from MJLab training: waist 12-14,
// left upper body 15-21, right upper body 22-28. With wbc=false all of them
// follow the command, as in MJLab's "pd" upper-body mode: the policy's outputs
// for these joints were never applied in training.
static constexpr int UPPER_BODY_INDICES[NUM_UPPER_BODY_CMD] = {
    12, 13, 14,
    15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 26, 27, 28
};

// ---------------------------------------------------------------------------
// ONNX Policy wrapper
// ---------------------------------------------------------------------------
class OnnxPolicy {
public:
    OnnxPolicy(const std::string& model_path, PolicyType policy_type)
        : policy_type_(policy_type),
          env_(ORT_LOGGING_LEVEL_WARNING, "g1_policy") {
        session_options_.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);
        const size_t expected_inputs = IsRecurrent() ? 2 : 1;
        const size_t expected_outputs = IsRecurrent() ? 2 : 1;
        if (session_->GetInputCount() != expected_inputs) {
            throw std::runtime_error(
                "expected " + std::to_string(expected_inputs) +
                " ONNX policy input(s) for policy_type=" +
                PolicyTypeName(policy_type_) + ", got " +
                std::to_string(session_->GetInputCount()));
        }
        if (session_->GetOutputCount() != expected_outputs) {
            throw std::runtime_error(
                "expected " + std::to_string(expected_outputs) +
                " ONNX policy output(s) for policy_type=" +
                PolicyTypeName(policy_type_) + ", got " +
                std::to_string(session_->GetOutputCount()));
        }

        for (size_t i = 0; i < expected_inputs; ++i) {
            auto type_info = session_->GetInputTypeInfo(i);
            input_shapes_.push_back(type_info.GetTensorTypeAndShapeInfo().GetShape());
            auto name = session_->GetInputNameAllocated(i, allocator_);
            input_name_strs_.push_back(name.get());
            size_t size = ShapeElementCount(input_shapes_.back(), "input");
            input_sizes_.push_back(size);
        }
        for (auto& s : input_name_strs_) input_names_.push_back(s.c_str());

        if (input_sizes_[0] != OBS_DIM) {
            throw std::runtime_error(
                "expected ONNX policy obs input size " + std::to_string(OBS_DIM) +
                ", got " + std::to_string(input_sizes_[0]));
        }
        if (input_name_strs_[0] != "obs") {
            throw std::runtime_error(
                "expected ONNX policy input 0 to be named 'obs', got '" +
                input_name_strs_[0] + "'");
        }

        for (size_t i = 0; i < expected_outputs; ++i) {
            auto type_info = session_->GetOutputTypeInfo(i);
            output_shapes_.push_back(type_info.GetTensorTypeAndShapeInfo().GetShape());
            output_sizes_.push_back(ShapeElementCount(output_shapes_.back(), "output"));
            auto name = session_->GetOutputNameAllocated(i, allocator_);
            output_name_strs_.push_back(name.get());
        }
        for (auto& s : output_name_strs_) output_names_.push_back(s.c_str());

        if (output_sizes_[0] != NUM_ACTION) {
            throw std::runtime_error(
                "expected ONNX policy actions output size " + std::to_string(NUM_ACTION) +
                ", got " + std::to_string(output_sizes_[0]));
        }
        if (output_name_strs_[0] != "actions") {
            throw std::runtime_error(
                "expected ONNX policy output 0 to be named 'actions', got '" +
                output_name_strs_[0] + "'");
        }

        if (IsRecurrent()) {
            if (input_name_strs_[1] != "h_in") {
                throw std::runtime_error(
                    "expected recurrent ONNX input 1 to be named 'h_in', got '" +
                    input_name_strs_[1] + "'");
            }
            if (output_name_strs_[1] != "h_out") {
                throw std::runtime_error(
                    "expected recurrent ONNX output 1 to be named 'h_out', got '" +
                    output_name_strs_[1] + "'");
            }
            const std::vector<int64_t> expected_hidden_shape = {1, 1, GRU_HIDDEN_DIM};
            if (input_shapes_[1] != expected_hidden_shape) {
                throw std::runtime_error(
                    "expected recurrent ONNX h_in shape " +
                    ShapeString(expected_hidden_shape) + ", got " +
                    ShapeString(input_shapes_[1]));
            }
            if (output_shapes_[1] != expected_hidden_shape) {
                throw std::runtime_error(
                    "expected recurrent ONNX h_out shape " +
                    ShapeString(expected_hidden_shape) + ", got " +
                    ShapeString(output_shapes_[1]));
            }
            if (output_sizes_[1] != input_sizes_[1]) {
                throw std::runtime_error(
                    "recurrent ONNX h_in and h_out sizes do not match");
            }
            hidden_shape_ = input_shapes_[1];
            hidden_state_.assign(input_sizes_[1], 0.0f);
        }
    }

    std::vector<float> infer(std::vector<float>& obs) {
        if (obs.size() != input_sizes_[0]) {
            throw std::runtime_error(
                "expected observation size " + std::to_string(input_sizes_[0]) +
                ", got " + std::to_string(obs.size()));
        }
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
        std::vector<Ort::Value> input_tensors;
        input_tensors.push_back(Ort::Value::CreateTensor<float>(
            memory_info, obs.data(), input_sizes_[0],
            input_shapes_[0].data(), input_shapes_[0].size()));
        if (IsRecurrent()) {
            input_tensors.push_back(Ort::Value::CreateTensor<float>(
                memory_info, hidden_state_.data(), hidden_state_.size(),
                hidden_shape_.data(), hidden_shape_.size()));
        }

        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr},
            input_names_.data(), input_tensors.data(), input_tensors.size(),
            output_names_.data(), output_names_.size());
        auto* action_data = output_tensors[0].GetTensorMutableData<float>();
        std::vector<float> actions(action_data, action_data + output_sizes_[0]);

        if (IsRecurrent()) {
            auto* hidden_data = output_tensors[1].GetTensorMutableData<float>();
            hidden_state_.assign(hidden_data, hidden_data + hidden_state_.size());
        }
        return actions;
    }

    void ResetHiddenState() {
        std::fill(hidden_state_.begin(), hidden_state_.end(), 0.0f);
    }

    bool IsRecurrent() const {
        return policy_type_ == PolicyType::kGruMlp;
    }

    std::string DescribeSignature() const {
        std::ostringstream oss;
        oss << "inputs:";
        for (size_t i = 0; i < input_name_strs_.size(); ++i) {
            oss << " " << input_name_strs_[i] << ShapeString(input_shapes_[i]);
        }
        oss << " outputs:";
        for (size_t i = 0; i < output_name_strs_.size(); ++i) {
            oss << " " << output_name_strs_[i] << ShapeString(output_shapes_[i]);
        }
        return oss.str();
    }

private:
    static size_t ShapeElementCount(
        const std::vector<int64_t>& shape, const std::string& label) {
        if (shape.empty()) {
            throw std::runtime_error("ONNX " + label + " shape is empty");
        }
        size_t size = 1;
        for (const auto dim : shape) {
            if (dim <= 0) {
                throw std::runtime_error(
                    "ONNX " + label + " shape must be static for deployment");
            }
            size *= static_cast<size_t>(dim);
        }
        return size;
    }

    static std::string ShapeString(const std::vector<int64_t>& shape) {
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) {
                oss << ",";
            }
            oss << shape[i];
        }
        oss << "]";
        return oss.str();
    }

    PolicyType policy_type_;
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;
    Ort::AllocatorWithDefaultOptions allocator_;
    std::vector<std::string> input_name_strs_;
    std::vector<const char*> input_names_;
    std::vector<std::vector<int64_t>> input_shapes_;
    std::vector<size_t> input_sizes_;
    std::vector<std::string> output_name_strs_;
    std::vector<const char*> output_names_;
    std::vector<std::vector<int64_t>> output_shapes_;
    std::vector<size_t> output_sizes_;
    std::vector<int64_t> hidden_shape_;
    std::vector<float> hidden_state_;
};

// ---------------------------------------------------------------------------
// ROS2 Node — Full-Body RL Policy Deploy (velocity + upper body tracking)
// ---------------------------------------------------------------------------
class G1RLDeployNode : public rclcpp::Node {
public:
    G1RLDeployNode() : Node("g1_rl_deploy_node"), time_(0.0), global_phase_(0.0f),
                       running_policy_(false), state_received_(false) {

        // Declare parameters
        this->declare_parameter<std::string>("policy_type", "gru_mlp");
        this->declare_parameter<std::string>("hand_type", "default");
        this->declare_parameter<std::string>("policy_path", "");
        this->declare_parameter<std::string>("policy_paths.gru_mlp.default",
            "/workspace/ros2_ws/install/g1_rl_deploy/share/g1_rl_deploy/models_isaaclab/g1_vel_gru_default/policy.onnx");
        this->declare_parameter<std::string>("policy_paths.gru_mlp.inspire",
            "/workspace/ros2_ws/install/g1_rl_deploy/share/g1_rl_deploy/models_isaaclab/g1_vel_gru_inspire/policy.onnx");
        this->declare_parameter<std::string>("policy_paths.mlp.default",
            "/workspace/ros2_ws/install/g1_rl_deploy/share/g1_rl_deploy/models_isaaclab/g1_vel_mlp_default/policy.onnx");
        this->declare_parameter<std::string>("policy_paths.mlp.inspire",
            "/workspace/ros2_ws/install/g1_rl_deploy/share/g1_rl_deploy/models_isaaclab/g1_vel_mlp_inspire/policy.onnx");
        this->declare_parameter<double>("control_dt", 0.02);
        this->declare_parameter<double>("standup_duration", 3.0);
        this->declare_parameter<double>("gait_period", 0.6);
        this->declare_parameter<bool>("wbc", false);
        // MJLab max_command_delta_from_current: with wbc=false each upper-body
        // target is clamped to the measured position +- this many radians.
        this->declare_parameter<double>("upper_body_max_delta", 1.5);
        this->declare_parameter<double>("upper_body_max_velocity", 4.0);
        // Range of the upper-body commands in training (MJLab
        // UPPER_BODY_JOINT_RANGES, 80% of the joint limits; wrists fixed at 0).
        this->declare_parameter<std::vector<double>>("upper_body_command_limits.lower", {
            -2.0944, -0.416, -0.416,
            -2.47136, -1.27056, -2.0944, -0.83776, 0.0, 0.0, 0.0,
            -2.47136, -1.8012, -2.0944, -0.83776, 0.0, 0.0, 0.0});
        this->declare_parameter<std::vector<double>>("upper_body_command_limits.upper", {
            2.0944, 0.416, 0.416,
            2.13632, 1.8012, 2.0944, 1.67552, 0.0, 0.0, 0.0,
            2.13632, 1.27056, 2.0944, 1.67552, 0.0, 0.0, 0.0});
        this->declare_parameter<std::vector<double>>("cmd_vel_limits.lin_vel_x", {-0.5, 0.5});
        this->declare_parameter<std::vector<double>>("cmd_vel_limits.lin_vel_y", {-0.5, 0.5});
        this->declare_parameter<std::vector<double>>("cmd_vel_limits.ang_vel_z", {-1.0, 1.0});
        this->declare_parameter<std::vector<double>>("default_joint_pos", std::vector<double>{
            -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
             0.0, 0.0, 0.0, 0.35, 0.18, 0.0, 0.87, 0.0, 0.0, 0.0,
             0.35,-0.18, 0.0, 0.87, 0.0, 0.0, 0.0});
        // Action scale for all 29 joints
        this->declare_parameter<std::vector<double>>("action_scale", std::vector<double>(NUM_ACTION, 0.44));

        // Read parameters
        const std::string policy_type_param = this->get_parameter("policy_type").as_string();
        policy_type_ = PolicyTypeFromString(policy_type_param);
        const std::string hand_type = HandTypeFromString(this->get_parameter("hand_type").as_string());
        std::string model_path = this->get_parameter("policy_path").as_string();
        if (model_path.empty()) {
            const std::string key = std::string("policy_paths.") + PolicyTypeName(policy_type_) + "." + hand_type;
            model_path = this->get_parameter(key).as_string();
        }
        control_dt_ = this->get_parameter("control_dt").as_double();
        standup_duration_ = this->get_parameter("standup_duration").as_double();
        gait_period_ = this->get_parameter("gait_period").as_double();
        wbc_ = this->get_parameter("wbc").as_bool();
        upper_body_max_delta_ = this->get_parameter("upper_body_max_delta").as_double();
        upper_body_max_vel_ = this->get_parameter("upper_body_max_velocity").as_double();
        default_pos_ = this->get_parameter("default_joint_pos").as_double_array();
        action_scale_ = this->get_parameter("action_scale").as_double_array();
        if (default_pos_.size() != NUM_MOTOR) {
            throw std::runtime_error(
                "default_joint_pos must contain " + std::to_string(NUM_MOTOR) +
                " values");
        }
        if (action_scale_.size() != NUM_ACTION) {
            throw std::runtime_error(
                "action_scale must contain " + std::to_string(NUM_ACTION) +
                " values");
        }
        upper_body_cmd_lower_ =
            this->get_parameter("upper_body_command_limits.lower").as_double_array();
        upper_body_cmd_upper_ =
            this->get_parameter("upper_body_command_limits.upper").as_double_array();
        if (upper_body_cmd_lower_.size() != NUM_UPPER_BODY_CMD ||
            upper_body_cmd_upper_.size() != NUM_UPPER_BODY_CMD) {
            throw std::runtime_error(
                "upper_body_command_limits.lower and .upper must contain " +
                std::to_string(NUM_UPPER_BODY_CMD) + " values");
        }
        for (int i = 0; i < NUM_UPPER_BODY_CMD; ++i) {
            if (upper_body_cmd_lower_[i] > upper_body_cmd_upper_[i]) {
                throw std::runtime_error(
                    "upper_body_command_limits.lower must not exceed .upper");
            }
        }

        auto lim_x = this->get_parameter("cmd_vel_limits.lin_vel_x").as_double_array();
        auto lim_y = this->get_parameter("cmd_vel_limits.lin_vel_y").as_double_array();
        auto lim_z = this->get_parameter("cmd_vel_limits.ang_vel_z").as_double_array();
        vel_limit_x_ = {static_cast<float>(lim_x[0]), static_cast<float>(lim_x[1])};
        vel_limit_y_ = {static_cast<float>(lim_y[0]), static_cast<float>(lim_y[1])};
        vel_limit_z_ = {static_cast<float>(lim_z[0]), static_cast<float>(lim_z[1])};

        // Load policy
        RCLCPP_INFO(
            this->get_logger(), "Loading full-body policy (%s): %s",
            PolicyTypeName(policy_type_), model_path.c_str());
        RCLCPP_INFO(this->get_logger(), "WBC mode: %s", wbc_ ? "true" : "false");
        policy_ = std::make_unique<OnnxPolicy>(model_path, policy_type_);
        RCLCPP_INFO(this->get_logger(), "Policy signature: %s",
                    policy_->DescribeSignature().c_str());
        last_action_.resize(NUM_ACTION, 0.0f);

        auto qos = rclcpp::SensorDataQoS().keep_last(1);

        // Subscribers
        joint_states_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            "/joint_states", qos,
            [this](const sensor_msgs::msg::JointState::SharedPtr msg) { JointStatesCallback(msg); });

        imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
            "/imu", qos,
            [this](const sensor_msgs::msg::Imu::SharedPtr msg) { ImuCallback(msg); });

        cmd_vel_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
            "/cmd_vel", qos,
            [this](const geometry_msgs::msg::Twist::SharedPtr msg) { CmdVelCallback(msg); });

        upper_body_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            "/upper_body_targets", qos,
            [this](const sensor_msgs::msg::JointState::SharedPtr msg) { UpperBodyCallback(msg); });

        orchestrator_state_sub_ = this->create_subscription<std_msgs::msg::String>(
            "/orchestrator/state", rclcpp::QoS(1).transient_local(),
            [this](const std_msgs::msg::String::SharedPtr msg) { OrchestratorStateCallback(msg); });

        // Publisher: all 29 joint commands
        joint_cmd_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
            "/joint_commands", qos);

        // 50 Hz control timer
        control_timer_ = rclcpp::create_timer(
            this, this->get_clock(),
            std::chrono::microseconds(static_cast<int>(control_dt_ * 1e6)),
            [this] { Control(); });

        // Initialize upper body command targets to defaults
        for (int i = 0; i < NUM_UPPER_BODY_CMD; ++i)
            upper_body_cmd_[i] = static_cast<float>(default_pos_[UPPER_BODY_INDICES[i]]);

        RCLCPP_INFO(this->get_logger(), "Waiting for /joint_states, /imu, /cmd_vel, /upper_body_targets...");
    }

private:
    void CmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg) {
        vel_cmd_[0] = std::clamp(static_cast<float>(msg->linear.x), vel_limit_x_[0], vel_limit_x_[1]);
        vel_cmd_[1] = std::clamp(static_cast<float>(msg->linear.y), vel_limit_y_[0], vel_limit_y_[1]);
        vel_cmd_[2] = std::clamp(static_cast<float>(msg->angular.z), vel_limit_z_[0], vel_limit_z_[1]);
    }

    void JointStatesCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
        for (size_t j = 0; j < msg->name.size(); ++j) {
            for (int i = 0; i < NUM_MOTOR; ++i) {
                if (msg->name[j] == JOINT_NAMES[i]) {
                    if (j < msg->position.size()) motor_q_[i] = msg->position[j];
                    if (j < msg->velocity.size()) motor_dq_[i] = msg->velocity[j];
                    break;
                }
            }
        }
        state_received_ = true;
    }

    void ImuCallback(const sensor_msgs::msg::Imu::SharedPtr msg) {
        imu_quat_[0] = msg->orientation.w;
        imu_quat_[1] = msg->orientation.x;
        imu_quat_[2] = msg->orientation.y;
        imu_quat_[3] = msg->orientation.z;
        imu_gyro_[0] = msg->angular_velocity.x;
        imu_gyro_[1] = msg->angular_velocity.y;
        imu_gyro_[2] = msg->angular_velocity.z;
    }

    void UpperBodyCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
        for (size_t j = 0; j < msg->name.size(); ++j) {
            for (int i = 0; i < NUM_UPPER_BODY_CMD; ++i) {
                if (msg->name[j] == JOINT_NAMES[UPPER_BODY_INDICES[i]]) {
                    // Keep the command inside the trained range: it is both an
                    // observation and the PD target of this joint.
                    bool clamped_low = false;
                    bool clamped_high = false;
                    if (j < msg->position.size()) {
                        const double raw = msg->position[j];
                        clamped_low = raw < upper_body_cmd_lower_[i];
                        clamped_high = raw > upper_body_cmd_upper_[i];
                        upper_body_cmd_[i] = static_cast<float>(std::clamp(
                            raw, upper_body_cmd_lower_[i], upper_body_cmd_upper_[i]));
                    }
                    float vel = 0.0f;
                    if (j < msg->velocity.size() && std::isfinite(msg->velocity[j])) {
                        const double v = std::clamp(
                            msg->velocity[j], -upper_body_max_vel_, upper_body_max_vel_);
                        if (!(clamped_low && v < 0.0) && !(clamped_high && v > 0.0)) {
                            vel = static_cast<float>(v);
                        }
                    }
                    upper_body_vel_[i] = vel;
                    break;
                }
            }
        }
    }

    void OrchestratorStateCallback(const std_msgs::msg::String::SharedPtr msg) {
        orchestrator_seen_ = true;
        const bool in_control = (msg->data == "control");
        if (in_control != orchestrator_in_control_) {
            orchestrator_in_control_ = in_control;
            if (!in_control) {
                ResetPolicyState();
            }
        }
    }

    void ResetPolicyState() {
        policy_->ResetHiddenState();
        std::fill(last_action_.begin(), last_action_.end(), 0.0f);
        global_phase_ = 0.0f;
        running_policy_ = false;
    }

    void Control() {
        if (!state_received_) return;

        sensor_msgs::msg::JointState cmd;
        cmd.header.stamp = this->now();

        time_ += control_dt_;

        // When the orchestrator is present, hold the policy idle (and keep GRU hidden state /
        // last_action reset) outside "control" mode so it never winds up open-loop in neutral.
        // Still publish default_pos_ so orchestrator sees /joint_commands before entering control.
        if (orchestrator_seen_ && !orchestrator_in_control_) {
            cmd.name.assign(JOINT_NAMES.begin(), JOINT_NAMES.end());
            cmd.position.assign(default_pos_.begin(), default_pos_.end());
            joint_cmd_pub_->publish(cmd);
            return;
        }

        if (!orchestrator_seen_ && time_ < standup_duration_) {
            // Standalone standup: interpolate to default pose
            cmd.name.assign(JOINT_NAMES.begin(), JOINT_NAMES.end());
            cmd.position.resize(NUM_MOTOR, 0.0);
            float ratio = std::clamp(static_cast<float>(time_ / standup_duration_), 0.0f, 1.0f);
            for (int i = 0; i < NUM_MOTOR; ++i)
                cmd.position[i] = (1.0 - ratio) * motor_q_[i] + ratio * default_pos_[i];

            if (!running_policy_) {
                static bool printed = false;
                if (!printed) {
                    RCLCPP_INFO(this->get_logger(), "Phase 1: Standing up (%.0fs)...", standup_duration_);
                    printed = true;
                }
            }
        } else {
            if (!running_policy_) {
                ResetPolicyState();
                running_policy_ = true;
                RCLCPP_INFO(
                    this->get_logger(), "Phase 2: policy active; waist/upper-body authority: %s",
                    wbc_ ? "policy" : "PD targets (wrists held at their targets)");
            }

            // Build observation (115 dims)
            std::vector<float> obs;
            obs.reserve(OBS_DIM);

            // 1. base_ang_vel (3)
            for (int i = 0; i < 3; ++i) obs.push_back(imu_gyro_[i]);

            // 2. projected_gravity (3)
            Eigen::Quaternionf q(imu_quat_[0], imu_quat_[1], imu_quat_[2], imu_quat_[3]);
            Eigen::Vector3f gravity_b = q.conjugate() * Eigen::Vector3f(0.0f, 0.0f, -1.0f);
            obs.push_back(gravity_b.x()); obs.push_back(gravity_b.y()); obs.push_back(gravity_b.z());

            // 3. velocity_commands (3)
            for (int i = 0; i < 3; ++i) obs.push_back(vel_cmd_[i]);

            // 4. gait_phase (2) — sin/cos
            global_phase_ += static_cast<float>(control_dt_ / gait_period_);
            global_phase_ = std::fmod(global_phase_, 1.0f);
            float cmd_norm = std::sqrt(vel_cmd_[0]*vel_cmd_[0] + vel_cmd_[1]*vel_cmd_[1] + vel_cmd_[2]*vel_cmd_[2]);
            if (cmd_norm < 0.1f) { obs.push_back(0.0f); obs.push_back(0.0f); }
            else { obs.push_back(std::sin(global_phase_ * 2.0f * M_PI)); obs.push_back(std::cos(global_phase_ * 2.0f * M_PI)); }

            // 5. joint_pos_rel (29) — all joints
            for (int i = 0; i < NUM_MOTOR; ++i)
                obs.push_back(motor_q_[i] - static_cast<float>(default_pos_[i]));

            // 6. joint_vel (29) — all joints
            for (int i = 0; i < NUM_MOTOR; ++i)
                obs.push_back(motor_dq_[i]);

            // 7. last_action (29) — all joints
            for (int i = 0; i < NUM_ACTION; ++i)
                obs.push_back(last_action_[i]);

            // 8. upper_body_command (17) — MJLab-order targets
            for (int i = 0; i < NUM_UPPER_BODY_CMD; ++i)
                obs.push_back(upper_body_cmd_[i]);

            // Infer — outputs 29 actions. Some joints are overridden below.
            auto raw_action = policy_->infer(obs);
            last_action_ = raw_action;

            // Publish all 29 joints. Start from policy targets for joints that
            // remain under RL authority.
            cmd.name.assign(JOINT_NAMES.begin(), JOINT_NAMES.end());
            cmd.position.resize(NUM_MOTOR);
            cmd.velocity.assign(NUM_MOTOR, 0.0);
            for (int i = 0; i < NUM_MOTOR; ++i)
                cmd.position[i] = raw_action[i] * action_scale_[i] + default_pos_[i];

            if (!wbc_) {
                // Override all 17 upper-body targets, wrists included. The CBF
                // publishes only the 11 non-wrist joints (with velocity feedforward),
                // so the wrists hold their default pose with zero velocity.
                for (int i = 0; i < NUM_UPPER_BODY_CMD; ++i) {
                    const int motor_idx = UPPER_BODY_INDICES[i];
                    const double current = motor_q_[motor_idx];
                    const double raw = static_cast<double>(upper_body_cmd_[i]);
                    const double low = current - upper_body_max_delta_;
                    const double high = current + upper_body_max_delta_;
                    cmd.position[motor_idx] = std::clamp(raw, low, high);
                    cmd.velocity[motor_idx] = (raw < low || raw > high)
                        ? 0.0
                        : static_cast<double>(upper_body_vel_[i]);
                }
            }

            static int print_counter = 0;
            if (++print_counter % 250 == 0) {
                RCLCPP_INFO(this->get_logger(), "t=%.1f cmd_vel=[%.2f,%.2f,%.2f]",
                            time_, vel_cmd_[0], vel_cmd_[1], vel_cmd_[2]);
            }
        }

        joint_cmd_pub_->publish(cmd);
    }

    // ROS2
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_states_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr upper_body_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr orchestrator_state_sub_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_cmd_pub_;
    rclcpp::TimerBase::SharedPtr control_timer_;

    // Policy
    std::unique_ptr<OnnxPolicy> policy_;
    std::vector<float> last_action_;

    // Parameters
    std::vector<double> default_pos_, action_scale_;
    std::vector<double> upper_body_cmd_lower_, upper_body_cmd_upper_;
    double control_dt_, standup_duration_, gait_period_;
    double upper_body_max_delta_{1.5};
    double upper_body_max_vel_{4.0};
    std::array<float, 2> vel_limit_x_, vel_limit_y_, vel_limit_z_;
    PolicyType policy_type_{PolicyType::kMlp};
    bool wbc_{false};

    // State
    double time_;
    float global_phase_;
    bool running_policy_;
    bool state_received_;
    bool orchestrator_seen_{false};
    bool orchestrator_in_control_{false};
    std::array<float, NUM_MOTOR> motor_q_ = {};
    std::array<float, NUM_MOTOR> motor_dq_ = {};
    std::array<float, 4> imu_quat_ = {};
    std::array<float, 3> imu_gyro_ = {};
    std::array<float, 3> vel_cmd_ = {0.0f, 0.0f, 0.0f};
    std::array<float, NUM_UPPER_BODY_CMD> upper_body_cmd_ = {};
    std::array<float, NUM_UPPER_BODY_CMD> upper_body_vel_ = {};
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<G1RLDeployNode>());
    rclcpp::shutdown();
    return 0;
}
