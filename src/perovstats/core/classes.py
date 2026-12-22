from dataclasses import dataclass

import numpy as np


@dataclass
class Grain:
    """
    Dataclass for storing data on individual grains in an image.

    Parameters
    ----------
    grain_id : int
        Unique identifier for the grain.
    indented: bool
        Whether the grain has a detected indent or not.
    grain_image : np.ndarray | None
        A mask of the grain taken from the high-passed image.
    grain_mask : np.ndarray | None
        A binary mask of the outline of the singular grain.
    grain_area : float | None
        Area of the grain in nm^2.
    grain_circularity_rating : float | None
        A rating of 0-1 giving how close the shape of the grain is to a circle.
    grain_volume: float | None
        Volume of the grain in nm^3
    indent_mask: np.ndarray | None
        Boolean mask containing indent lines detected within the grain.
    grain_bbox: tuple[int]
        The bounding box coords of the grain relative to the image's mask.
    """
    grain_id: int
    indented: bool = False
    is_lowest_extreme: bool = False
    is_highest_extreme: bool = False
    grain_image: np.ndarray | None = None
    grain_mask: np.ndarray | None = None
    grain_mask_outline: np.ndarray | None = None
    grain_area: float | None = None
    grain_circularity_rating: float | None = None
    grain_volume: float | None = None
    indent_mask: np.ndarray | None = None
    grain_bbox: tuple[int] | None = None
    grain_size_px: tuple[int] | None = None
    grain_centre_coords: tuple[int] | None = None

    def to_dict(self) -> dict:
        """
        Create and return a dictionary containing all values to be saved to a csv
        from this class.
        This does not include larger data structures such as np.ndarrays (masks, images).

        Returns
        -------
        dict
            Dictionary of all values to be saved to csv.
        """

        return {
            "grain_id": self.grain_id,
            "grain_area": self.grain_area,
            "grain_circularity": self.grain_circularity_rating,
            "grain_volume": self.grain_volume,
            "indented": self.indented,
            "bbox_centre_x": self.grain_centre_coords[0],
            "bbox_centre_y": self.grain_centre_coords[1],
            "bbox_width_px": self.grain_size_px[0],
            "bbox_height_px": self.grain_size_px[1],
            "is_lowest_extreme": self.is_lowest_extreme,
            "is_highest_extreme": self.is_highest_extreme,
        }


@dataclass
class ImageData:
    """
    Dataclass for storing overall data for a processed image,
    including average stats for the grains within the image.

    Parameters
    ----------
    success : bool
        Boolean value, True if all steps completed so far have been successful.
        If False, next steps are not run as data may be missing.
    mask : np.ndarray
        Boolean mask showing grain outlines.
    high_pass : np.ndarray
        Image showing the frequencies left above the frequency cutoff after performing a fourier transform.
    low_pass : np.ndarray
        Image showing the frequencies cut off by a fourier transform.
    smears : np.ndarray
        Mask of smear areas found.
    smears_removed : bool
        True or False depending if smears was run and completed.
    smear_percent : float
        The percentage of the total grain area that was removed by smear detection.
    grains : dict[int, Grain]
        Dictionary containing all grains as class objects, with an id int as the key.
    edge_grains : dict[int, Grain]
        Dictionary containing all grains that touch the edge of the image as class objects, with an id int as the key.
    smear_grains : dict[int, Grain]
        Dictionary containing all grains that touch a smear area as class objects, with an id int as the key.
    filename : str
        The name of the original file without the extension.
    mask_rgb : np.ndarray
        Image of the mask with grains coloured in for easier viewing.
    grains_per_nm2 : float
        The amount of grains in the image for every nm^2.
    mask_size_x_nm : float
        The width of the image in nm.
    mask_size_y_nm : float
        The height of the image in nm.
    mask_area_nm : float
        The area of the image in nm^2.
    num_grains : int
        The total number of grains in the image.
    cutoff_freq_nm : float
        The frequency to cutoff during the highpass of the fourier transform in nm.
    cutoff : float
        The actual cutoff for the fourier transform.
    mean_grain_area : float
        The mean area of grains in the image.
    median_grain_area : float
        The median area of grains in the image.
    mode_grain_area : float
        The mode area of grains in the image.
    pixel_to_nm_scaling : float
        Image scaling of pixels to nm.
    threshold : float
        The threshold used for segmentation.
    mask_areas : list[float]
        A list of floats containing the areas for each grain.
    circularity_data : list[float]
        A list of floats containing the circularity rating for each grain (0-1).
    """
    success: bool | None = None
    image_original: np.ndarray | None = None
    image_flattened: np.ndarray | None = None
    mask: np.ndarray | None = None
    indent_mask: np.ndarray | None = None
    high_pass: np.ndarray | None = None
    low_pass: np.ndarray | None = None
    smears: np.ndarray | None = None
    smears_removed: bool | None = None
    smear_percent: float | None = None
    grains: dict[int, Grain] | None = None
    edge_grains: dict[int, Grain] | None = None
    smear_grains: dict[int, Grain] | None = None
    filename: str | None = None
    mask_rgb: np.ndarray | None = None
    grains_per_nm2: float | None = None
    mask_size_x_nm: float | None = None
    mask_size_y_nm: float | None = None
    mask_area_nm: float | None = None
    num_grains: int | None = None
    cutoff_freq_nm: float | None = None
    cutoff: float | None = None
    mean_grain_area: float | None = None
    median_grain_area: float | None = None
    mode_grain_area: float | None = None
    pixel_to_nm_scaling: float | None = None
    threshold: float | None = None
    mask_areas: list[float] | None = None
    circularity_data: list[float] | None = None

    def to_dict(self) -> dict:
        """
        Create and return a dictionary containing all values to be saved to a csv
        from this class.
        This does not include larger data structures such as np.ndarrays (masks, images).

        Returns
        -------
        dict
            Dictionary of all values to be saved to csv.
        """
        return {
            "filename": self.filename,
            "num_grains": self.num_grains,
            "grains_per_nm2": self.grains_per_nm2,
            "mask_size_x_nm": self.mask_size_x_nm,
            "mask_size_y_nm": self.mask_size_y_nm,
            "mask_area_nm": self.mask_area_nm,
            "pixel_to_nm_scaling": self.pixel_to_nm_scaling,
            "mean_grain_area_nm2": self.mean_grain_area,
            "median_grain_area_nm2": self.median_grain_area,
            "mode_grain_area_nm2": self.mode_grain_area,
            "smears_removed": self.smears_removed,
            "smear_percent": self.smear_percent,
        }


@dataclass
class PerovStats:
    """
    Class for all data collected in a run of PerovStats consisting of
    the input config for access during the process and data on each image processed.

    Parameters
    ----------
    images : list[ImageData] | None
        A list of all images inputted, containing the class object for each.
    config : dict[str, any] | None
        A dictionary containing all the confg options used, with the key being the name.
    cutoff_nm : float | None
        The cutoff frequency in nm found for the set of images. Set by config or
        finding the cutoff freq of one image and applied to all, therefore is defined
        in this parent dataclass.
    """
    images: list[ImageData] | None = None
    config: dict[str, any] | None = None
    cutoff_nm: float | None = None
    output_dir: str | None = None
