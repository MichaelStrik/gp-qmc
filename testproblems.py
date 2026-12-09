import numpy as np
from scipy.integrate import solve_bvp, quad
from scipy.stats import Normal
# parallel
from multiprocess import Process, Queue
from os import cpu_count
# fem
import ufl
from mpi4py import MPI
from dolfinx import fem
from dolfinx import fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
from dolfinx import mesh, fem, default_scalar_type


class TestFunction:
    """Represents a relatively simple function in the RKHS of a given kernel intended as a benchmarking/test problem.
    
    The function maps IR^dim --> IR and is constructed via a linear combination of anchored kernels, i.e. kernels where the first argument 
    is fixed and in the second argument the input of the test function is inserted. In that sense, one anchor constitutes a function with 
    one input which we also refer to as an anchored kernel function. Thus, the resulting test function is then member of the reproducing-kernel 
    Hilbert space (RKHS) associated to the kernel.
    The anchor points and coefficients are randomly chosen by default, but can be manipulated by the user after initialisation of the object.

    Attributes:

        kernel : function
        Kernel function, takes two arguments from IR^dim and outputs a real number.

        dim : int
        Input dimension of the test function.

        anchors : np.array, size=(dim, num_anchors)
        Array of kernel anchors. One column corresponds to one anchor, a vector in IR^dim.

        num_anhors : int
        Number of anchors and thus number of anchored kernel functions in the linear combination.

        coefficients : np.array
        Coefficients to the num_anchors many anchored kernel functions.



    Methods:

        randomise(dim, num_anchors)
        Chooses 'num_anchors' many anchor points in IR^dim and 'num_anchors' many coefficients. 
        Anchor points are drawn from a uniform distribution Unif([-1/2, 1/2]^dim), while coefficients are drawn from a normal N(0, diag(1))^dim.

    """

    def __init__(self, kernel, dim, num_anchors):
        """

        Args:
            kernel : function(x,y)
            Kernel function. When applying kernel interpolation to the test function, the kernel used in the anchored kernel functions and the kernel used 
            in the kernel interpolation method should be the same for the test function to be in the RKHS.

            dim : int
            Dimensionality of the function

            anchors : np.array
            One row corresponds to one anchor.

            num_anchors : int
            Number of anchors and hence of anchored kernel functions.
        
        Methods:
            randomise

            kernel_norm
            Returns the kernel-induced norm of the test function.

            __call__
            Evaluates the test function.
        """
        
        self.kernel = kernel
        self.dim = dim
        self.num_anchors = num_anchors

        self.randomise(dim, num_anchors)


    def randomise(self, dim, num_anchors):
        """Chooses random kernel anchor points and coefficients.
        """
        rng = np.random.default_rng()

        self.anchors = rng.uniform(0, 1, size=(num_anchors, dim))
        self.coefficients = rng.normal(size=num_anchors)


    def kernel_norm(self):
        norm_squared = 0
        coefficients = self.coefficients
        anchors = self.anchors
        kernel = self.kernel
        for i in range(self.num_anchors):
            for j in range(self.num_anchors):
                norm_squared += coefficients[i]*coefficients[j]*kernel(anchors[i,:], anchors[j,:])

        return np.sqrt(norm_squared)


    def __call__(self, x, **kwargs):
        """Returns the test function's value at x.

        Args:
            x : np.array
            Input vector. If x is a matrix, each of its rows is interpreted as a single vector.

            **kwargs
            Ignored. Accepted for compatibility with the target convention of experiments.AbstractExperiment (e.g. threadlimit).
        """
        anchors      = self.anchors
        num_anchors  = self.num_anchors
        coefficients = self.coefficients

        if x.ndim == 2:
            num_inputs, _ = x.shape
        else:
            num_inputs = 1

        values = np.zeros((num_inputs, num_anchors))
        for i in range(num_anchors):
            values[:,i] = self.kernel(x, anchors[i,:])

        return np.dot(values, coefficients)



class EllipticProblemQOI:
    def __init__(self, dim, f = lambda x: x, q=4/3):
        self.dim = dim
        self.f = f
        self.q = q


    # ode solver
    def a(self, x, y):
        q = self.q
        pi = np.pi
        
        result = np.ones_like(x)
        for j in range(self.dim):
            result += y[j]/(1+(j*pi)**q)*np.sin(j*pi*x)
        return result


    def dx_a(self, x, y):
        q = self.q
        pi = np.pi
        
        result = np.zeros_like(x)
        for j in range(self.dim):
            result += y[j]*j*pi/(1+(j*pi)**q)*np.cos(j*pi*x)
        return result


    def solve(self, y, Nx = 2, tol=1e-6):
        """
        y:  parameter
        Nx: initial mesh resolution
        """
        def rhs(x, u):
            u0 = u[[1]]
            u1 = -(self.f(x) + self.dx_a(x,y))/self.a(x,y)
            return np.vstack((u0, u1))

        def bc(ya, yb):
            return np.array([ya[0], yb[0]])
            
        # mesh and initial guess
        x = np.linspace(0, 1, num=Nx)
        u = np.zeros((2,Nx))

        return solve_bvp(rhs, bc, x, u, tol=tol)
    
    
    # call
    def __call__(self, y, threadlimit=cpu_count()-1):
        if y.ndim == 1:
            y = y[np.newaxis,:]
            y_rows = 1
            y_cols = y.shape[1]
        elif y.ndim==2:
            y_rows, y_cols = y.shape
        assert y_cols == self.dim
        
        qoi = np.zeros(y_rows) # quantity of interest

        # parallelisation helpers
        def worker(input, output):
            for func, args in iter(input.get, 'STOP'):
                result = func(*args)
                output.put(result)
        def calc_qoi(idx, y_row):
            solobj = self.solve(y_row)
            u_sol = lambda x: solobj.sol(x)[0]
            res = quad(u_sol, a=1/8, b=3/8)[0]
            return idx, res
        processes = []
        N_PROCESSES = max(threadlimit, 1)
        task_queue = Queue()
        done_queue = Queue()
        TASKS = [(calc_qoi, (row_idx, y_row)) for row_idx, y_row in enumerate(y)]
        for task in TASKS:
            task_queue.put(task)
        for i in range(N_PROCESSES):
            processes.append(Process(target=worker, args=(task_queue, done_queue)))
            processes[-1].start()
        for task in TASKS:
            idx, res = done_queue.get()
            qoi[idx] = res
        for process in processes:
            task_queue.put('STOP')
        for process in processes:
            process.join()

        # for row in range(y_rows):
        #     solobj = self.solve(y[row,:])
        #     u_sol = lambda x: solobj.sol(x)[0]
        #     qoi[row] = quad(u_sol, a=1/8, b=3/8)[0]

        return qoi



class EllipticProblemFE:
    """
    References:
        [1] Kaarnioja, V., Kazashi, Y., Kuo, F.Y., Nobile, F., Sloan, I.H.: Fast approximation by periodic kernel-based lattice-point interpolation with 
            application in uncertainty quantification. Numer. Math. 150, 33–77 (2022).
    """
    c = 0.2 # constant entering the diffusion coefficient, see a_diff_fun and [1]

    def __init__(self, dim, Nx, coefficients_type="uniform", f = lambda x: x[0], q=4/3):
        # spaces
        domain = mesh.create_unit_interval(MPI.COMM_SELF, Nx-1)
        V = fem.functionspace(domain, ("Lagrange", 1))
        # boundary conditions
        uD = fem.Constant(domain, default_scalar_type(0.0))
        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_connectivity(fdim, tdim)
        boundary_facets = mesh.exterior_facet_indices(domain.topology)
        boundary_dofs = fem.locate_dofs_topological(V, fdim, boundary_facets)
        bc = fem.dirichletbc(uD, boundary_dofs, V)
        # class attributes
        self.dim = dim
        self.f = f
        self.q = q
        self.domain = domain
        self.V = V
        self.bc = bc
        self.Nx = Nx
        # set transform for parametrization of coefficients
        self.coefficients_type = coefficients_type.lower()
        if type(coefficients_type) == str:
            coefficients_type = coefficients_type.lower()
        if coefficients_type=="uniform":
            self.transform = self.transform_uniform
        elif coefficients_type=="arcsine" or coefficients_type=="arcsin":
            self.transform = self.transform_arcsine
        elif coefficients_type=="lognormal":
            self.transform = self.transform_normal
        else:
            raise TypeError("Coefficient type not known.")
        # define variational form
        # functions
        self.a_diff = fem.Function(V) # spatially varying diffusion coefficient
        self.u = ufl.TrialFunction(V)
        self.v = ufl.TestFunction(V)
        self.f_ufl = fem.Function(V)
        self.f_ufl.interpolate(self.f)
        # formulation
        self.a = self.a_diff*ufl.dot(ufl.grad(self.u), ufl.grad(self.v)) * ufl.dx
        self.L = self.f_ufl * self.v * ufl.dx
        self.linear_problem = LinearProblem(
                    self.a,
                    self.L,
                    bcs=[self.bc],
                    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                    petsc_options_prefix="Poisson",
        )
        # error computation
        self.u_h    = fem.Function(V) # fem solution
        self.u_hn   = fem.Function(V) # surrogate/interpolated solution
        self.u_err  = fem.Function(V)
        self.L2error_form = fem.form(ufl.inner(self.u_err, self.u_err)*ufl.dx)
        self.energy_error_form= fem.form(self.a_diff*ufl.dot(ufl.grad(self.u_err), ufl.grad(self.u_err)) * ufl.dx)

    # fem solver
    def a_diff_fun(self, x, y):
        c = EllipticProblemFE.c
        q = self.q
        dim = self.dim
        def eta(x, j, c, q):
            return c*j**(-q)*np.sin(j*np.pi*x[0])
        a_star  = 1.0
        a_y     = 0.0
        for j in range(1,dim+1):
            a_y += y[j-1]*eta(x,j,c,q)
        if self.coefficients_type == "lognormal":
            return np.exp(a_y)
        return a_star + a_y
    
    @staticmethod
    def transform_uniform(y):
        return y
    
    @staticmethod
    def transform_arcsine(y):
        return 1/np.sqrt(6)*np.sin(2*np.pi*y)
    
    def transform_normal(self, y):
        X = Normal(mu=0,sigma=1)
        return X.icdf(y)
    
    def solve(self, y):
        # compute coefficients
        y = self.transform(y)
        self.a_diff.interpolate(lambda x: self.a_diff_fun(x,y))

        linear_problem = self.linear_problem
        linear_problem.solve()
        return linear_problem

    def error_to_fem(self, y, dof_coefficients):
        self.u_h.interpolate(self.solve(y).u)           # solve pde. interpolation is exact
        # construct error function
        self.u_err.x.array[:] = self.u_h.x.array - dof_coefficients
        # L2 error
        L2_error_local = fem.assemble_scalar(self.L2error_form)
        L2error = np.sqrt(self.domain.comm.allreduce(L2_error_local, op=MPI.SUM))
        # energy error
        energy_error_local = fem.assemble_scalar(self.energy_error_form)
        energy_error = np.sqrt(self.domain.comm.allreduce(energy_error_local, op=MPI.SUM))

        return L2error, energy_error

    def __call__(self, y, threadlimit=cpu_count()):
        if y.ndim == 1:
            y = y[np.newaxis,:]
            y_rows = 1
            y_cols = y.shape[1]
        elif y.ndim==2:
            y_rows, y_cols = y.shape
        assert y_cols == self.dim
        
        fem_coefficients = np.zeros((y_rows, self.Nx))

        def pde_worker(input, output, ydim, Nx, coefficients_type, f, q):
            elliptic_problem = EllipticProblemFE(ydim, Nx, coefficients_type, f, q)
            for row_idx, y in iter(input.get, 'STOP'):
                sol = elliptic_problem.solve(y)
                coefficients = np.array(sol.x)
                output.put((row_idx, coefficients))
        N_PROCESSES = min(cpu_count(),threadlimit)
        task_queue = Queue()
        done_queue = Queue()
        processes = []
        TASKS = [(row_idx, y_row) for row_idx, y_row in enumerate(y)]
        for task in TASKS:
            task_queue.put(task)
        for n in range(N_PROCESSES):
            processes.append(Process(target=pde_worker, args=(task_queue, done_queue, self.dim, self.Nx, self.coefficients_type, self.f, self.q)))
            processes[-1].start()
        for task in TASKS:
            row_idx, coefs = done_queue.get()
            fem_coefficients[row_idx,:] = coefs
        for n in range(N_PROCESSES):
            task_queue.put('STOP')
        for process in processes:
            process.join()

        return fem_coefficients



if __name__ == '__main__':
    # visuals
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    # kernel
    from kernels import UnanchoredSobolevKernel, AnchoredSobolevKernel

    def buildTestFunction(kernel_class, dim=2, weights_dimension=[1, 0.5], num_anchors=10):
        kernel = kernel_class(dim, weights_dimension=weights_dimension)
        return TestFunction(kernel, dim, num_anchors)

    dim = 2
    weights_dimension=[1, 0.5]
    
    # build test function with unanchored kernel
    print(f"Building test function based on {UnanchoredSobolevKernel.__name__}.")
    test_function = buildTestFunction(UnanchoredSobolevKernel, dim, weights_dimension, num_anchors=2)
    print("Done.")


    # build test function with unanchored kernel
    print(f"Building test function based on {AnchoredSobolevKernel.__name__}.")
    test_function = buildTestFunction(AnchoredSobolevKernel, dim, weights_dimension, num_anchors=2)
    print("Done.")


    # visualise
    nx, ny = (101, 101)
    X = np.linspace(0, 1, nx)
    Y = np.linspace(0, 1, ny)
    xv, yv = np.meshgrid(X, Y)
    xv = xv.flatten() # put the coordinates into a long, thin matrix
    yv = yv.flatten()
    points = np.stack((xv, yv), axis=-1)

    Z = test_function(points)

    # surface plot
    triang = Triangulation(xv, yv) # there is some shape issue here probably. haven't read https://stackoverflow.com/questions/55577981/plotly-plot-trisurf-isnt-working-with-arange-arrays yet
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_trisurf(xv, yv, Z, linewidth=0.2, antialiased=True)
    ax.set_title("3D Surface Plot: Randomly generated, kernel-based function")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("sin(x*y)")

    plt.show()


    # 1d test
    kernel_class = AnchoredSobolevKernel
    print(f"Building test function based on {kernel_class.__name__}.")
    test_function = buildTestFunction(kernel_class, dim=1, weights_dimension=[1], num_anchors=2)
    
    X = np.linspace(0,1, 1000)
    Y = test_function(X[:,None])
    ax = plt.plot(X, Y)
    plt.title(f"Test function based on {kernel_class.__name__}")
    plt.show()