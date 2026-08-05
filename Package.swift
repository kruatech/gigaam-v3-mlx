// swift-tools-version: 5.10

import PackageDescription

let package = Package(
    name: "GigaAMV3MLX",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "GigaAMKit",
            targets: ["GigaAMKit"]
        ),
        .executable(
            name: "gigaamkit",
            targets: ["GigaAMKitCLI"]
        )
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.31.3")),
        .package(url: "https://github.com/apple/swift-numerics", from: "1.0.0")
    ],
    targets: [
        .target(
            name: "GigaAMKit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "Numerics", package: "swift-numerics")
            ],
            path: "Sources/GigaAMKit"
        ),
        .executableTarget(
            name: "GigaAMKitCLI",
            dependencies: ["GigaAMKit"],
            path: "Sources/GigaAMKitCLI"
        ),
        .testTarget(
            name: "GigaAMKitTests",
            dependencies: ["GigaAMKit"],
            path: "Tests/GigaAMKitTests"
        )
    ]
)
