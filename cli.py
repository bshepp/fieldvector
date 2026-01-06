#!/usr/bin/env python3
"""FieldVector Command Line Interface"""

import argparse
import sys


def cmd_build(args):
    from src.utils.io import load_field, get_field_info
    from src.tiling import tile_dem, patches_to_metadata
    from src.embedding import compute_embeddings_batch_from_config
    from src.index import build_index
    from src.config import get_preset, load_config, validate_config
    
    print(f"Loading field: {args.input}")
    data = load_field(args.input)
    info = get_field_info(data)
    print(f"  Shape: {info['shape']}, Range: [{info['min']:.3f}, {info['max']:.3f}]")
    
    try:
        config = get_preset(args.config)
        print(f"Using preset: {args.config}")
    except ValueError:
        config = load_config(args.config)
    
    errors = validate_config(config)
    if errors:
        print(f"Config errors: {errors}")
        sys.exit(1)
    
    print(f"Tiling with patch_size={args.patch_size}")
    patches = tile_dem(data, patch_size=args.patch_size)
    print(f"  Generated {len(patches)} patches")
    
    print("Computing embeddings...")
    embeddings = compute_embeddings_batch_from_config(patches, config)
    print(f"  Embedding shape: {embeddings.shape}")
    
    print("Building index...")
    metadata = patches_to_metadata(patches)
    for pid in metadata:
        metadata[pid]['source'] = str(args.input)
    
    index = build_index(embeddings, metadata, space=config.space, normalize=config.normalize)
    index.signature_config = config.to_dict()
    
    print(f"Saving to: {args.output}")
    index.save(args.output)
    print("Done!")


def cmd_query(args):
    from src.index import TerrainIndex
    
    print(f"Loading index: {args.input}")
    index = TerrainIndex.load(args.input)
    stats = index.get_stats()
    print(f"  Patches: {stats['n_patches']}, Dim: {stats['embedding_dim']}")
    
    if args.patch is not None:
        results = index.query_by_id(args.patch, k=args.k)
        print(f"\nSimilar patches to #{args.patch}:")
        for pid, dist, meta in results:
            print(f"  #{pid}: distance={dist:.4f}")


def cmd_info(args):
    from src.index import TerrainIndex
    index = TerrainIndex.load(args.input)
    stats = index.get_stats()
    print(f"Index: {args.input}")
    print(f"  Patches: {stats['n_patches']}")
    print(f"  Dim: {stats['embedding_dim']}")


def main():
    parser = argparse.ArgumentParser(description="FieldVector - 2D Field Similarity Search")
    subparsers = parser.add_subparsers(dest='command')
    
    build_p = subparsers.add_parser('build')
    build_p.add_argument('input')
    build_p.add_argument('--output', '-o', default='field.idx')
    build_p.add_argument('--patch-size', '-p', type=int, default=64)
    build_p.add_argument('--config', '-c', default='default')
    
    query_p = subparsers.add_parser('query')
    query_p.add_argument('input')
    query_p.add_argument('--patch', type=int)
    query_p.add_argument('--k', type=int, default=10)
    
    info_p = subparsers.add_parser('info')
    info_p.add_argument('input')
    
    args = parser.parse_args()
    
    if args.command == 'build':
        cmd_build(args)
    elif args.command == 'query':
        cmd_query(args)
    elif args.command == 'info':
        cmd_info(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

