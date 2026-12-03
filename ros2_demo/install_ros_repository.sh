set -e

apt-get update
apt-get install -y curl locales software-properties-common

locale-gen en_US en_US.UTF-8
update-locale LANG=en_US.UTF-8

add-apt-repository -y universe

ROS_APT_SOURCE_VERSION=$(curl -fsSL \
  https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
  | /usr/bin/python3.12 -c "import sys,json; print(json.load(sys.stdin)['tag_name'])")

curl -fL -o /tmp/ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.noble_all.deb"

dpkg -i /tmp/ros2-apt-source.deb

apt-get update

echo "ROS 2 repository configured successfully"