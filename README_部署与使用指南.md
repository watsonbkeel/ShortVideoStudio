# 短视频工作台（Short Video Studio）部署与使用指南

## 1. 访问地址与初始密码
- **本机访问**：`http://127.0.0.1:8765`
- **Tailscale 内网地址**：`http://<你的 Tailscale IP>:8765`（工作台首页会显示实际 IP）
- **初始登录密码**：首次启动前必须设置环境变量 `STUDIO_PASSWORD`，未设置时程序会拒绝初始化并提示。密码通过 PBKDF2 加盐哈希存储于 `_studio/studio_config.json`，可在网页「模型与微云配置」随时修改；连续输错 5 次自动锁定该 IP 10 分钟。

```bash
# 首次启动示例
export STUDIO_PASSWORD='换成你自己的强密码'
./start_studio.sh
```

## 2. 公网服务器 Nginx 转发配置
将同目录 `nginx.conf.example` 复制到公网 IP 服务器的 `/etc/nginx/conf.d/short_video_studio.conf`，把其中的 `<TAILSCALE_IP>` 替换为本机实际的 Tailscale IP，确保公网服务器已加入同一个 Tailscale 网络且能 `curl http://<TAILSCALE_IP>:8765/api/health` 返回 `{"ok":true}`，然后执行：
```bash
sudo nginx -t && sudo nginx -s reload
```

## 3. 首次绑定腾讯微云（支持远程手机扫码）
1. 登录工作台 → 点击左侧 **「⚙️ 模型与微云配置」**；
2. 确认右侧固定目录为 `AI+小程序培训课件/宣传/寒假招生`、提取码为 `chen`；
3. 点击 **「🔄 刷新微云登录二维码」**，工作台会实时显示微云登录页的二维码；
4. 用手机**微信扫码**确认登录（微信登录态通常可持续数周），登录成功后状态会变为绿色「微云已连接」，持久保存在 `_studio/weiyun_profile/`；
5. 之后每次合并完整成片，会自动上传到微云固定目录并生成提取码为 `chen` 的分享链接。如未来某天登录态过期，随时在公网网页点「刷新微云登录二维码」远程扫码续期即可。

## 4. 开机自启（可选）
如需 Mac 重启后自动在后台常驻运行工作台：
```bash
cp /Users/watson/ShortVideoStudio/com.watson.shortvideostudio.plist ~/Library/LaunchAgents/
launchctl load -w ~/Library/LaunchAgents/com.watson.shortvideostudio.plist
```
停止自启：
```bash
launchctl unload -w ~/Library/LaunchAgents/com.watson.shortvideostudio.plist
```
