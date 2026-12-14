# ssd-llm as a macOS LaunchAgent

A user agent that starts `ssd-llm serve` at login and restarts it if it
crashes. launchd does not expand `~` or `$HOME`, so edit the plist first.

```bash
# 1. Install the binary (path used in the plist: ~/.cargo/bin/ssd-llm)
cargo install --path .

# 2. Copy the plist and replace YOUR_USER and the model path
cp packaging/launchd/com.ssd-llm.server.plist ~/Library/LaunchAgents/
sed -i '' "s|YOUR_USER|$USER|g" ~/Library/LaunchAgents/com.ssd-llm.server.plist
open -e ~/Library/LaunchAgents/com.ssd-llm.server.plist   # set the model path

# 3. Check and load
plutil -lint ~/Library/LaunchAgents/com.ssd-llm.server.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.ssd-llm.server.plist

# Status, logs, stop
launchctl print gui/$(id -u)/com.ssd-llm.server | head
tail -f ~/Library/Logs/ssd-llm.log
launchctl bootout gui/$(id -u)/com.ssd-llm.server
```

To use the config file instead of arguments, remove the model path and
`--port` entries from `ProgramArguments`, so it reads only `ssd-llm` and
`serve`, and put the settings in `~/.config/ssd-llm/ssd-llm.toml`.
