   transformation = {
        "z_as_y": args.z_as_y if args.x_as_x else True,
        "x_as_x": args.x_as_x,  # Default X as X if not specified
        "y_as_x": args.y_as_x,
        "x_as_y": args.x_as_y,
        "negate_x": args.negate_x,
        "negate_y": args.negate_y,
        "negate_z": args.negate_z,
    }

transformation = {
        "z_as_y": args.z_as_y if args.x_as_x else True,
        "x_as_x": args.x_as_x,  # Default X as X if not specified
        "y_as_x": args.y_as_x,
        "x_as_y": args.x_as_y,
        "negate_x": args.negate_x,
        "negate_y": args.negate_y,
        "negate_z": args.negate_z,
    }

    # Validate the directory path
    # if not os.path.isdir(args.ply_dir):
    #     print("Provided path is not a directory.")
    #     sys.exit(1)

    # Get all PLY files in the directory
    
    depth_map = np.load("depth.npy")
    image = cv2.imread("test.png")
    bb = np.load("bb_boxes.npy")
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    i = 0
    point_clouds = []
    t1 = time.time()
    for points in bb:
        # Resize image and adjust depth map if necessary
        image = cv2.resize(image, (640, 192))
        
    # Bounding box coordinates [x_min, y_min, x_max, y_max]
        bounding_box = [points[0] * (640/1280), points[1]* (192/720), points[2]* (640/1280), points[3]* (192/720)]
        # print(bounding_box)
        output_file = str(i) + ".ply"
    # Generate the PLY file
        point_cloud = npy_to_ply.depth_to_ply_with_color_with_bbox(depth_map, image, bounding_box, output_file)
        point_clouds.append(point_cloud)
        i += 1