#!/bin/bash
<<COMMENT
#
# 2024-06-30 Orin NX/Nano and CVB F305  Orin firmware upgrade shell v1.0 
# 2024-06-30 Orin NX/Nano and CVB F305  Orin 固件升级脚本V1.0 
#
COMMENT

clear
str_ver="# R36 (release), REVISION: 4.0"

red_print(){
	echo -e "\e[1;31m$1\e[0m"
}
green_print(){
	echo -e "\e[1;32m$1\e[0m"
}

red_print "------------F305 Orin NX/Nano 固件升级Firmware Upgrade----------------------"
echo ''
echo $PWD

str=$(cat /etc/nv_tegra_release)
if [[ $str == *$str_ver* ]]; then
	echo $str_ver
	green_print 'JetPack is corret, JetPack版本匹配继续'
else
	echo $str_ver
	red_print 'JetPack is not corret check and run again, JetPack版本不匹配,检查后再运行'
	exit
fi

echo "Config dtbo"
sudo cp rootfs/boot/tegra234-p3767-camera-p3768-f305-fzcam-4lanes.dtbo /boot/
sudo cp rootfs/boot/tegra234-p3767-0000-f305-board.dtbo /boot/
sudo /opt/nvidia/jetson-io/config-by-hardware.py -n 2="Camera GMSL F305L 4Lanes"

echo ""
echo "(0) Exit Menu Press 0 (0 退出)"
echo '(1) Orin Nano 4GB'
echo '(2) Orin Nano 8GB'
green_print '(3) Orin NX 8GB'
green_print '(4) Orin NX 16GB'

echo "----------输入上述选项--------------"
read input
echo '先备份内核镜像/boot/Image和设备树/boot/dtb/dtb 再升级, Backup and upgrade Image and DTB'

case $input in
	0)
		exit;;
	1)
		green_print 'Orin Nano 4GB'
		if [ -e /boot/dtb/kernel_tegra234-p3768-0000+p3767-0004-nv-super.dtb ]
		then
			sudo cp /boot/dtb/kernel_tegra234-p3768-0000+p3767-0004-nv-super.dtb /boot/dtb/kernel_tegra234-p3768-0000+p3767-0004-nv-super.dtb.backup
			sudo cp $PWD/rootfs/boot/dtb/tegra234-p3768-0000+p3767-0004-nv-super.dtb /boot/dtb/kernel_tegra234-p3768-0000+p3767-0004-nv-super.dtb
			green_print 'DTB use kernel_tegra234-p3768-0000+p3767-0004-nv-super.dtb'
		fi
		;;
	2)
		green_print 'Orin Nano 8GB' 
		if [ -e /boot/dtb/kernel_tegra234-p3768-0000+p3767-0003-nv-super.dtb ]
		then
			sudo cp /boot/dtb/kernel_tegra234-p3768-0000+p3767-0003-nv-super.dtb /boot/dtb/kernel_tegra234-p3768-0000+p3767-0003-nv-super.dtb.backup
			sudo cp $PWD/rootfs/boot/dtb/tegra234-p3768-0000+p3767-0003-nv-super.dtb /boot/dtb/kernel_tegra234-p3768-0000+p3767-0003-nv-super.dtb
			green_print 'DTB use kernel_tegra234-p3768-0000+p3767-0003-nv-super.dtb'
		fi
		;;
	3)
		green_print 'Orin NX 8GB'
		if [ -e /boot/dtb/kernel_tegra234-p3768-0000+p3767-0001-nv-super.dtb ]
		then
			sudo cp /boot/dtb/kernel_tegra234-p3768-0000+p3767-0001-nv-super.dtb /boot/dtb/kernel_tegra234-p3768-0000+p3767-0001-nv-super.dtb.backup
			sudo cp $PWD/rootfs/boot/dtb/tegra234-p3768-0000+p3767-0001-nv-super.dtb /boot/dtb/kernel_tegra234-p3768-0000+p3767-0001-nv-super.dtb
			green_print 'DTB use kernel_tegra234-p3768-0000+p3767-0001-nv-super.dtb'
		fi
		;;
	4)
		green_print 'Orin NX 16GB' 
		if [ -e /boot/dtb/kernel_tegra234-p3768-0000+p3767-0000-nv-super.dtb ]
		then
			sudo cp /boot/dtb/kernel_tegra234-p3768-0000+p3767-0000-nv-super.dtb /boot/dtb/kernel_tegra234-p3768-0000+p3767-0000-nv-super.dtb.backup
			sudo cp $PWD/rootfs/boot/dtb/tegra234-p3768-0000+p3767-0000-nv-super.dtb /boot/dtb/kernel_tegra234-p3768-0000+p3767-0000-nv-super.dtb
			green_print 'DTB use kernel_tegra234-p3768-0000+p3767-0000-nv-super.dtb'
		fi
		;;
esac

#
sudo mkdir backup.lib/
cp --parents /lib/modules/$(uname -r)/kernel/drivers/spi/spidev.ko backup.lib/
cp --parents /lib/modules/$(uname -r)/kernel/drivers/spi/spi-tegra114.ko backup.lib/
cp --parents /lib/modules/$(uname -r)/kernel/drivers/media/v4l2-core/videodev.ko backup.lib/

green_print 'Copy kernel modules'
sudo cp rootfs/lib/modules/$(uname -r)/updates/drivers/net/ethernet/realtek/r8168.ko /lib/modules/$(uname -r)/updates/drivers/net/ethernet/realtek/

sudo cp rootfs/lib/modules/$(uname -r)/kernel/drivers/spi/spidev.ko  /lib/modules/$(uname -r)/kernel/drivers/spi/spidev.ko
sudo cp rootfs/lib/modules/$(uname -r)/kernel/drivers/spi/spi-tegra114.ko  /lib/modules/$(uname -r)/kernel/drivers/spi/spi-tegra114.ko

sudo mkdir -p /lib/modules/$(uname -r)/updates/drivers/net/can/spi/
sudo cp rootfs/lib/modules/$(uname -r)/updates/drivers/net/can/spi//mcp251xfd.ko  /lib/modules/$(uname -r)/updates/drivers/net/can/spi/
echo "mcp251xfd" | sudo tee /etc/modules-load.d/mcp251xfd.conf

sudo cp rootfs/lib/modules/$(uname -r)/kernel/drivers/media/v4l2-core/videodev.ko /lib/modules/$(uname -r)/kernel/drivers/media/v4l2-core/videodev.ko

green_print "4G/5G modules"
sudo cp rootfs/lib/modules/$(uname -r)/kernel/drivers/usb/serial/usb_wwan.ko /lib/modules/$(uname -r)/kernel/drivers/usb/serial/usb_wwan.ko
sudo cp rootfs/lib/modules/$(uname -r)/kernel/drivers/usb/serial/option.ko /lib/modules/$(uname -r)/kernel/drivers/usb/serial/option.ko
sudo cp rootfs/lib/modules/$(uname -r)/kernel/drivers/net/usb/usbnet.ko  /lib/modules/$(uname -r)/kernel/drivers/net/usb/usbnet.ko
sudo cp rootfs/lib/modules/$(uname -r)/kernel/drivers/net/usb/cdc-wdm.ko /lib/modules/$(uname -r)/kernel/drivers/net/usb/cdc-wdm.ko
sudo cp rootfs/lib/modules/$(uname -r)/kernel/drivers/net/usb/qmi_wwan_q.ko /lib/modules/$(uname -r)/kernel/drivers/net/usb/
sudo insmod /lib/modules/$(uname -r)/kernel/drivers/net/usb/usbnet.ko
sudo insmod /lib/modules/$(uname -r)/kernel/drivers/net/usb/cdc-wdm.ko
sudo insmod /lib/modules/$(uname -r)/kernel/drivers/net/usb/qmi_wwan_q.ko


green_print "BL WIFI Modules"
sudo mkdir -p /lib/modules/5.15.148-tegra/updates/drivers/net/wireless/realtek/rtl8852be/
sudo cp rootfs/lib/modules/5.15.148-tegra/updates/drivers/net/wireless/realtek/rtl8852be/rtl8852be.ko /lib/modules/5.15.148-tegra/updates/drivers/net/wireless/realtek/rtl8852be/
sudo insmod /lib/modules/5.15.148-tegra/updates/drivers/net/wireless/realtek/rtl8852be/rtl8852be.ko

echo '' 
sudo cp /boot/Image /boot/Image.backup
sudo cp rootfs/boot/Image /boot/ 

sudo cp rootfs/lib/modules/$(uname -r)/updates/drivers/media/i2c/fzcama.ko /lib/modules/$(uname -r)/updates/drivers/media/i2c/
sudo cp rootfs/lib/modules/$(uname -r)/updates/drivers/media/i2c/fzcamb.ko /lib/modules/$(uname -r)/updates/drivers/media/i2c/
sudo insmod /lib/modules/$(uname -r)/updates/drivers/media/i2c/fzcama.ko
sudo insmod /lib/modules/$(uname -r)/updates/drivers/media/i2c/fzcamb.ko
sudo depmod -a

echo 'Copy and config camera service'
sudo cp fzcam_app/etc/fzcam_cfg.ini /etc/
sudo cp fzcam_app/usr/local/bin/fzcam_cfg /usr/local/bin/
sudo cp fzcam_app/usr/local/bin/fzcam_ui /usr/local/bin/
sudo chmod +x /usr/local/bin/fzcam_ui
sudo chmod +x /usr/local/bin/fzcam_cfg

sudo cp fzcam_app/fzcam_cfg.service /etc/systemd/system/
sudo chmod 644 /etc/systemd/system/fzcam_cfg.service 
sudo systemctl enable  /etc/systemd/system/fzcam_cfg.service 
sudo systemctl daemon-reload



###############################################Replace
# 定义原始内容和目标内容（使用转义处理特殊字符）
OLD_TEXT="MENU LABEL Custom Header Config: <CSI Camera GMSL F305L 4Lanes>"
NEW_TEXT="MENU LABEL Custom Header Config: <CSI Camera GMSL F305L 4Lanes> <HDR40 Jetson F305 BOARD CONFIG>"

# 目标文件名（通过参数传入）
TARGET_FILE="/boot/extlinux/extlinux.conf"

cat $TARGET_FILE
echo ''
echo ''

# 检查参数是否提供
if [ -z "$TARGET_FILE" ]; then
    echo "错误：请指定目标文件名！用法: $0 文件名" >&2
    exit 1
fi

# 检查文件是否存在
if [ ! -f "$TARGET_FILE" ]; then
    echo "错误：文件 $TARGET_FILE 不存在！" >&2
    exit 1
fi

sed -i.bak "s#^${OLD_TEXT}\$#${NEW_TEXT}#" "$TARGET_FILE"

NEW_REGEX_TEXT="MENU LABEL Custom Header Config:.*"
sed -i "s#${NEW_REGEX_TEXT}#${NEW_TEXT}#" "$TARGET_FILE"

# 验证替换结果
if grep -qF "$NEW_TEXT" "$TARGET_FILE"; then
    #echo "替换成功！修改后的行内容："
    #grep -F "$NEW_TEXT" "$TARGET_FILE"
    echo 'Success'
else
    echo "替换Header失败:未找到匹配内容" >&2
    exit 1
fi


OLD_TEXT="OVERLAYS /boot/tegra234-p3767-camera-p3768-f305-fzcam-4lanes.dtbo"
NEW_TEXT="OVERLAYS /boot/tegra234-p3767-camera-p3768-f305-fzcam-4lanes.dtbo,/boot/tegra234-p3767-0000-f305-board.dtbo"
NEW_REGEX_TEXT="OVERLAYS /boot/tegra234-p3767-camera-p3768-f305-fzcam-4lanes.dtbo.*"
sed -i "s#${NEW_REGEX_TEXT}#${NEW_TEXT}#" "$TARGET_FILE"

if grep -q "$NEW_TEXT" "$TARGET_FILE"; then
    #echo "替换成功！修改后的行内容："
    #grep "$NEW_TEXT" "$TARGET_FILE"
    echo 'Success'
else
    echo "替换OVERLAYS失败:未找到匹配内容" >&2
    exit 1
fi
###############################################


green_print 'Upgrade f305* firmware success, please press Enter to reboot Jetson Orin'
read key

sudo reboot

