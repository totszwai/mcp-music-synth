# Changelog

## [0.2.0](https://github.com/totszwai/mcp-music-synth/compare/v0.1.0...v0.2.0) (2026-12-28)


### Features

* **applio:** cap CPU threads, set Windows priority, and log device ([#20](https://github.com/totszwai/mcp-music-synth/issues/20)) ([6953cc8](https://github.com/totszwai/mcp-music-synth/commit/6953cc8f55e1108e3f2314685bd316557357f783))
* configurable F0 octave clamp, ceiling, and manual fixes ([#16](https://github.com/totszwai/mcp-music-synth/issues/16)) ([5466866](https://github.com/totszwai/mcp-music-synth/commit/546686601f3a8a9377e9e736cbf4929aa6be9981))
* run yue-server at below-normal priority with configurable CPU cap ([#19](https://github.com/totszwai/mcp-music-synth/issues/19)) ([9891c78](https://github.com/totszwai/mcp-music-synth/commit/9891c786548449c927e2b4687a883afe2f6de1bc))


### Bug Fixes

* align f0_octave_fixes with Applio's leading pad ([#18](https://github.com/totszwai/mcp-music-synth/issues/18)) ([1ad76e5](https://github.com/totszwai/mcp-music-synth/commit/1ad76e52c54faf1bf7c3297cf8e52e6d47e202aa))

## [0.1.0](https://github.com/totszwai/mcp-music-synth/compare/v0.0.1...v0.1.0) (2026-12-17)


### Features

* add RMVPE threshold and F0 cleanup options to convert_voice ([def2a53](https://github.com/totszwai/mcp-music-synth/commit/def2a5397ebd44538d51a8882a143f2882d0a150))
* add RMVPE threshold and F0 cleanup options to convert_voice ([67b52a2](https://github.com/totszwai/mcp-music-synth/commit/67b52a2ba48a63ceecad21321df6b7403a9fc7f3))


### Bug Fixes

* snap short octave flips in F0 cleanup ([#14](https://github.com/totszwai/mcp-music-synth/issues/14)) ([e8ce812](https://github.com/totszwai/mcp-music-synth/commit/e8ce8127d6a17ea68fb5e442358c2acf09341c36))
