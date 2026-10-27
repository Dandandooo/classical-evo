{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
      python = pkgs.python3.override { packageOverrides = self: super: { torch = super.torch.override { rocmSupport = true; cudaSupport = false; triton = self.triton-no-cuda; }; }; };
    in {
      devShells.x86_64-linux.default = pkgs.mkShell {
        packages = [ (python.withPackages (ps: with ps; [ torch transformers datasets tensorboard ])) ];
        shellHook = ''export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"'';
      };
    };
}
