# Module for Fourier interpolation of 2D functions sampled on a polar grid
# Author: A. Corstanje (a.corstanje@astro.ru.nl), 2020 - 2023
#
# See article: A. Corstanje et al. 2023, JINST 18 P09005, arXiv 2306.13514, doi 10.1088/1748-0221/18/09/P09005 
# Please cite this when using code and/or methods in your analysis

import bisect
import math
import numpy as np
import scipy.interpolate as intp


class interp2d_fourier:
    """
    Produce a callable instance (given by the function __call__) to interpolate a function value(x, y)
    sampled at the input positions (x, y)

    Parameters
    ----------
    x : np.ndarray
        1D array of x positions of simulated antennas
    y : np.ndarray
        idem for y
    values : np.ndarray
        the function values (as 1D array) at positions (x, y)
    radial_method : str, default='cubic'
        the interp1d method for interpolating Fourier components along the radial axis
    fill_value : array-like or (array-like, array_like) or “extrapolate”, default='extrapolate'
        the fill value to pass to interp1d to use for a radius outside the min..max radius interval from
        the input. Set to 'extrapolate' to extrapolate beyond radial limits; accuracy outside the interval is limited.
        If set to None, the `fill_value` is set such the output is constant for r < r_min, and 0 for r > r_max.
    recover_concentric_rings : bool, default=False
        set True if the grid is not purely circular-symmetric; results may not be accurate.
    """
    @classmethod
    def get_ordering_indices(cls, x, y):
        """
        Produces ordering indices to create (radius, phi) 2D-array from unordered x and y (1D-)arrays.

        Parameters
        ----------
        x : np.ndarray
            1D array of x positions
        y : np.ndarray
            1D array of y positions
        """

        radius = np.sqrt(x ** 2 + y ** 2)
        phi = np.arctan2(y, x)  # uses interval -pi..pi
        phi = np.around(phi, 15)  # based on observation that offsets from 0 up to 1e-16 can result from arctan2
        phi[phi < 0] += 2 * np.pi  # put into 0..2pi for ordering.
        phi_sorting = np.argsort(phi)
        # Assume star-shaped pattern, i.e. radial # steps = number of (almost) identical phi-values
        # May not work very near (0, 0)
        cls._phi0 = phi[phi_sorting][0]

        test = phi[phi_sorting] - cls._phi0
        radial_steps = len(np.where(np.abs(test) < 0.0001)[0])
        phi_steps = len(phi_sorting) // radial_steps
        phi_sorting = phi_sorting.reshape((phi_steps, radial_steps))
        indices = np.argsort(radius[phi_sorting], axis=1)
        for i in range(phi_steps):  # Sort by radius; should be possible without for-loop...
            phi_sorting[i] = phi_sorting[i][indices[i]]
        ordering_indices = phi_sorting.T  # get shape (radial_steps, phi_steps)

        return ordering_indices

    @classmethod
    def cos_sin_components(cls, fourier, n_value_dims=0):
        """
        Convert complex FFT as from np.fft.rfft to real-valued cos, sin components
        """

        fourier_axis = -1 - n_value_dims

        cos_components = 2 * np.real(fourier)
        sin_components = -2 * np.imag(fourier)

        # Index helpers
        index0 = [slice(None)] * cos_components.ndim
        indexN = [slice(None)] * cos_components.ndim

        index0[fourier_axis] = 0
        indexN[fourier_axis] = -1

        cos_components[tuple(index0)] *= 0.5
        cos_components[tuple(indexN)] *= 0.5

        return cos_components, sin_components


    # def cos_sin_components(cls, fourier):
    #     """
    #     Convert complex FFT as from np.fft.rfft to real-valued cos, sin components

    #     Parameters
    #     -----------
    #     fourier : np.ndarray
    #         complex Fourier components, with Fourier series running along the last axis.
    #     """
    #     cos_components = 2 * np.real(fourier)
    #     cos_components[..., 0] *= 0.5
    #     cos_components[..., -1] *= 0.5
    #     sin_components = -2 * np.imag(fourier)

    #     return cos_components, sin_components

    def __init__(self, x, y, values, radial_method='cubic', fill_value='extrapolate', recover_concentric_rings=False):
        # Convert (x, y) to (r, phi), make 2d position array, sorting positions and values by r and phi
        radius = np.sqrt(x ** 2 + y ** 2)

        ordering_indices = self.get_ordering_indices(x, y)
        values_ordered = np.copy(values)[ordering_indices]

        # Store the (unique) radius values
        self.radial_axis = radius[ordering_indices][:, 0]
        # Check if the radius does not vary along angular direction (with tolerance)
        if np.max(np.std(radius[ordering_indices], axis=1)) > 0.1 * np.min(radius):
            if not recover_concentric_rings:
                raise ValueError("Radius must be (approx.) constant along angular direction. "
                                 "You can try to \"fix\" that by using \"recover_concentric_rings=True\"")
            else: # TODO check behavior of recover_concentric_rings==True
                self.radial_axis = np.mean(radius[ordering_indices], axis=1)
                values_ordered_interpolated = []
                for radius_slice, values_slice in zip(np.moveaxis(radius[ordering_indices], 0, 1), np.moveaxis(values_ordered, 0, 1)):
                    intpf = intp.interp1d(radius_slice, values_slice, axis=0, kind=radial_method, fill_value='extrapolate')

                    values_ordered_interpolated.append(intpf(self.radial_axis))

                    values_ordered = np.stack(values_ordered_interpolated, axis=1)
                # for x, y in zip(radius[ordering_indices].T, values_ordered.T):
                #     intpf = intp.interp1d(
                #         x, y, axis=0, kind=radial_method, fill_value='extrapolate')
                #     values_ordered_interpolated.append(intpf(self.radial_axis))
                # values_ordered = np.array(values_ordered_interpolated).T

        self._value_shape = values_ordered.shape[2:] if values_ordered.ndim > 2 else ()
        self._n_value_dims = len(self._value_shape)

        # FFT over the angular direction, for each radius
        self.angular_FFT = np.fft.rfft(values_ordered, axis=1)
        length = values_ordered.shape[1]
        self.angular_FFT /= float(length)  # normalize
        # Produce interpolator function, interpolating the FFT components as a function of radius

        # Instance attribute, so that it survives pickling and is not overwritten by other grids
        self._phi0 = type(self)._phi0

        fill_value_orig = fill_value
        if fill_value is None:
            fill_value = (self.angular_FFT[0], np.zeros_like(self.angular_FFT[0]))
        self.interpolator_radius = intp.interp1d(
            self.radial_axis, self.angular_FFT, axis=0, kind=radial_method, fill_value=fill_value, bounds_error=False
        )  # Interpolates the Fourier components along the radial axis

        self._setup_fast_eval(radial_method, fill_value_orig)

        return

    def _setup_fast_eval(self, radial_method, fill_value):
        """
        Precompute what is needed for a fast evaluation in __call__.

        interp1d with kind 'linear', 'slinear', 'quadratic', 'cubic' (or an integer order >= 1) is an
        interpolating B-spline of order k (make_interp_spline). At any radius only k+1 B-spline basis
        functions are nonzero. So we store the spline coefficients of the real cos/sin Fourier components,
        and per call evaluate k+1 basis values and do one small matrix-vector product that also
        performs the angular Fourier sum.
        For other kinds or fill values, __call__ uses the original (slower) path.
        """
        self._fast = False
        order = {'linear': 1, 'slinear': 1, 'quadratic': 2, 'cubic': 3}.get(radial_method, radial_method)
        if not (isinstance(order, (int, np.integer)) and order >= 1):
            return
        if isinstance(fill_value, str) and fill_value == 'extrapolate':
            self._fill_none = False
        elif fill_value is None:
            self._fill_none = True
        else:
            return

        cos_c, sin_c = self.cos_sin_components(self.angular_FFT, self._n_value_dims)  # (Nradial, Nmodes, *value_shape)
        Nradial = len(self.radial_axis)
        self._n_modes = cos_c.shape[1]
        cs_by_radius = np.concatenate((cos_c, sin_c), axis=1).reshape(Nradial, -1)  # (Nradial, 2 Nmodes * Nvalues)

        spline = intp.make_interp_spline(self.radial_axis, cs_by_radius, k=order, axis=0)
        Ncoef = spline.c.shape[0]
        self._spl_k = order
        self._spl_t = spline.t
        # B-spline coefficients, shape (Ncoef, 2 Nmodes, Nvalues)
        self._spl_c = np.ascontiguousarray(spline.c.reshape(Ncoef, 2 * self._n_modes, -1))
        # Evaluates all basis functions at once (as a spline with identity coefficients)
        self._spl_basis = intp.BSpline(spline.t, np.eye(Ncoef), order, extrapolate=True)
        self._spl_t_list = [float(v) for v in spline.t]
        self._modes = np.arange(self._n_modes, dtype=float)
        self._fast = True

    def _fast_call_scalar(self, x, y):
        """
        Same as _fast_call, for a single position given as Python / numpy scalars, with minimal overhead.
        """
        radius = math.hypot(x, y)
        phi = math.atan2(y, x) - self._phi0
        rmin, rmax = self.radial_axis[0], self.radial_axis[-1]
        if self._fill_none:
            if radius > rmax:
                return np.zeros(self._value_shape)
            radius = max(radius, rmin)

        t, k = self._spl_t_list, self._spl_k
        Ncoef = self._spl_c.shape[0]
        i = min(max(bisect.bisect_right(t, radius) - 1, k), Ncoef - 1)

        # Cox-de Boor: the k+1 nonzero B-spline basis values on knot interval i (also valid when extrapolating)
        basis = [1.0] + [0.0] * k
        left = [0.0] * (k + 1)
        right = [0.0] * (k + 1)
        for j in range(1, k + 1):
            left[j] = radius - t[i + 1 - j]
            right[j] = t[i + j] - radius
            saved = 0.0
            for m in range(j):
                temp = basis[m] / (right[m + 1] + left[j - m])
                basis[m] = saved + right[m + 1] * temp
                saved = left[j - m] * temp
            basis[j] = saved

        angle = phi * self._modes
        trig = np.concatenate((np.cos(angle), np.sin(angle)))
        coeffs = np.multiply.outer(basis, trig).ravel()
        result = coeffs @ self._spl_c[i - k:i + 1].reshape(coeffs.size, -1)

        return result.reshape(self._value_shape)

    def _fast_call(self, x, y, max_fourier_mode=None):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        pos_shape = np.broadcast_shapes(x.shape, y.shape)
        radius = np.sqrt(x ** 2 + y ** 2).reshape(-1)
        phi = (np.arctan2(y, x) - self._phi0).reshape(-1)
        Npos = len(radius)
        k = self._spl_k
        Ncoef = self._spl_c.shape[0]

        r_eval = radius
        if self._fill_none:  # constant below r_min, zero above r_max (as in interp1d with fill tuple)
            r_eval = np.maximum(radius, self.radial_axis[0])

        # Interval index as in scipy's B-spline evaluation (clamped for extrapolation), and the k+1 nonzero basis values
        interval = np.clip(np.searchsorted(self._spl_t, r_eval, side='right') - 1, k, Ncoef - 1)
        basis_all = self._spl_basis(r_eval)  # (Npos, Ncoef)
        local_index = interval[:, None] + np.arange(-k, 1)  # (Npos, k+1)
        basis = np.take_along_axis(basis_all, local_index, axis=1)

        angle = phi[:, None] * np.arange(self._n_modes)  # (Npos, Nmodes)
        trig = np.concatenate((np.cos(angle), np.sin(angle)), axis=1)  # (Npos, 2 Nmodes)
        if max_fourier_mode is not None and max_fourier_mode + 1 < self._n_modes:
            trig[:, max_fourier_mode + 1:self._n_modes] = 0.0
            trig[:, self._n_modes + max_fourier_mode + 1:] = 0.0
        coeffs = (basis[:, :, None] * trig[:, None, :]).reshape(Npos, -1)  # (Npos, (k+1) * 2 Nmodes)

        if Npos == 1:
            i = interval[0]
            rows = self._spl_c[i - k:i + 1].reshape(-1, self._spl_c.shape[2])
            result = (coeffs[0] @ rows)[None, :]
        else:
            rows = self._spl_c[local_index].reshape(Npos, coeffs.shape[1], -1)
            result = np.einsum('pa,pav->pv', coeffs, rows)

        if self._fill_none:
            result[radius > self.radial_axis[-1]] = 0.0

        return result.reshape(pos_shape + self._value_shape)

    def __call__(self, x, y, max_fourier_mode=None):
        """
        Interpolate the input used in __init__ for input positions (x, y)

        Parameters
        ----------
        x : float or np.ndarray
            x positions as float or numpy ND array
        y : float or np.ndarray
            idem for y
        max_fourier_mode : int, optional
            cutoff for spatial frequencies along circles, i.e. do Fourier sum up to (incl.) this mode.
            Default None i.e. do all modes
        """
        if getattr(self, '_fast', False):
            if max_fourier_mode is None and np.ndim(x) == 0 and np.ndim(y) == 0:
                return self._fast_call_scalar(x, y)
            return self._fast_call(x, y, max_fourier_mode)

        radius = np.sqrt(x ** 2 + y ** 2)
        phi = np.arctan2(y, x) - self._phi0

        # Interpolate Fourier components over all values of radius
        fourier = self.interpolator_radius(radius)
        #fourier_len = fourier.shape[-1]

        fourier_axis = -1 - self._n_value_dims
        fourier_len = fourier.shape[fourier_axis]
        
        (cos_components, sin_components) = interp2d_fourier.cos_sin_components(fourier, self._n_value_dims)
        
        # Multipliers for Fourier modes, as k in cos(k*phi), sin(k*phi)
        limit = max_fourier_mode + 1 if max_fourier_mode is not None else fourier_len
        mult = np.linspace(0, limit - 1, limit).astype(int)

        fourier_axis = -1 - self._n_value_dims 

        angle = phi[..., None] * mult
        angle = angle[(...,) + (None,) * self._n_value_dims]

        # The Fourier sum done explicitly, as sum_k( c_k cos(k phi) + s_k sin(k phi) )
        result = np.sum(
            cos_components[..., 0:limit] * np.cos(angle)
            + sin_components[..., 0:limit] * np.sin(angle),
            axis=fourier_axis
        )

        return result

    # Some getters for the angular FFT, its radial interpolator function, and the radial axis points used

    def get_angular_FFT(self):

        return self.angular_FFT

    def get_angular_FFT_interpolator(self):

        return self.interpolator_radius

    def get_radial_axis(self):

        return self.radial_axis

