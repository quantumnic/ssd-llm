# Homebrew formula for ssd-llm.
#
# Builds from the tagged source tarball with cargo. Published in the
# quantumnic/tap tap:
#
#   brew install quantumnic/tap/ssd-llm
#
# Service configuration: `brew services start ssd-llm` runs `ssd-llm serve`
# with no arguments, so the model comes from the config file
# ~/.config/ssd-llm/ssd-llm.toml (or the file named by $SSD_LLM_CONFIG):
#
#   [model]
#   path = "/Users/you/models/model.gguf"   # absolute path
#   memory_budget = "8G"
#   [server]
#   port = 11434
#
# Logs go to #{var}/log/ssd-llm.log.
class SsdLlm < Formula
  desc "Run GGUF language models, streaming weights that do not fit in RAM from SSD"
  homepage "https://github.com/quantumnic/ssd-llm"
  url "https://github.com/quantumnic/ssd-llm/archive/refs/tags/v2.1.1.tar.gz"
  sha256 "9d20046e114bbebf138ae2720b18d12462823703859fad330f627a6f72dd64b3"
  license "MIT"
  head "https://github.com/quantumnic/ssd-llm.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args
  end

  service do
    run [opt_bin/"ssd-llm", "serve"]
    keep_alive crashed: true
    log_path var/"log/ssd-llm.log"
    error_log_path var/"log/ssd-llm.log"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/ssd-llm --version")
  end
end
