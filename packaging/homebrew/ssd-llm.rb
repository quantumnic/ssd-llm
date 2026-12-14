# Homebrew formula for ssd-llm.
#
# Builds from the tagged source tarball with cargo. Not published in any tap yet;
# install it from a checkout with:
#
#   brew install --formula ./packaging/homebrew/ssd-llm.rb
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
  url "https://github.com/quantumnic/ssd-llm/archive/refs/tags/v2.0.0.tar.gz"
  # TODO: PLACEHOLDER, not a real checksum. After the v2.0.0 tag has been
  # pushed, run:
  #   curl -sL https://github.com/quantumnic/ssd-llm/archive/refs/tags/v2.0.0.tar.gz | shasum -a 256
  # and replace the value below (or run `brew fetch --formula ./ssd-llm.rb` and copy the reported hash).
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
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
