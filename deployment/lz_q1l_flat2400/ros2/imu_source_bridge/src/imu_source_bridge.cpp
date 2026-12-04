#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>

class ImuSourceBridge : public rclcpp::Node {
 public:
  ImuSourceBridge() : Node("flat2400_imu_source_bridge") {
    input_ = declare_parameter<std::string>("input_topic", "/imu/data");
    auto output = declare_parameter<std::string>("output_topic", "/flat2400/imu");
    source_node_ = declare_parameter<std::string>("source_node", "robot_sensors");
    source_namespace_ = declare_parameter<std::string>("source_namespace", "/");
    if (input_ == output) throw std::runtime_error("Input and output topics must differ");
    pub_ = create_publisher<sensor_msgs::msg::Imu>(output, rclcpp::SensorDataQoS());
    sub_ = create_subscription<sensor_msgs::msg::Imu>(input_, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Imu::ConstSharedPtr msg, const rclcpp::MessageInfo & info) {
        if (!ready_) refresh();
        const auto & gid = info.get_rmw_message_info().publisher_gid;
        if (ready_ && std::equal(gid.data, gid.data + RMW_GID_STORAGE_SIZE, selected_.begin())) {
          // Preserve original sensor timestamp and frame. No axis conversion here.
          pub_->publish(*msg);
        }
      });
    timer_ = create_wall_timer(std::chrono::milliseconds(500), [this]() { refresh(); });
  }
 private:
  void refresh() {
    size_t matches = 0;
    for (const auto & endpoint : get_publishers_info_by_topic(input_)) {
      if (endpoint.node_name() == source_node_ && endpoint.node_namespace() == source_namespace_) {
        selected_ = endpoint.endpoint_gid();
        ++matches;
      }
    }
    ready_ = matches == 1;  // Ambiguous/missing sources produce no output.
  }
  std::string input_, source_node_, source_namespace_;
  std::array<uint8_t, RMW_GID_STORAGE_SIZE> selected_{};
  bool ready_ = false;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ImuSourceBridge>());
  rclcpp::shutdown();
  return 0;
}
