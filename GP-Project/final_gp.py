import numpy as np
import matplotlib.pyplot as plt
import random
import copy
import sympy as sp

def generate_data_set(func, low=-10, high=10, num_samples=2000, noise_level=0): #[0, 20] for log / [-10, 10] for sin and x
    x = np.random.uniform(low, high, num_samples)
    y = func(x)

    if noise_level > 0:
        noise = np.random.normal(0, noise_level, num_samples)
        y = y + noise

    return x, y


def target_func(x):
    return x**2 + 2*x + 1
    #return 0.2*x + np.sin(3*x)
    #return x**3 + np.log(x + 1)
class Node:

    const = 'const'
    var = 'var'
    u_op = 'unary'
    b_op = 'binary'

    def __init__(self, node_type, value, left=None, right=None):
        self.node_type = node_type
        self.value = value
        self.left = left
        self.right = right

    def evaluate(self, x):
        if self.node_type == Node.const:
            return np.full_like(x, self.value)

        if self.node_type == Node.var:
            return x
        
        if self.left:
            left_val = self.left.evaluate(x)
        else:
            left_val = None

        if self.right:
            right_val = self.right.evaluate(x)
        else:
            right_val = None

        ###############
        left_val = np.clip(left_val, -1e10, 1e10) if left_val is not None else None
        right_val = np.clip(right_val, -1e10, 1e10) if right_val is not None else None
        ###############

        if self.node_type == Node.b_op:

            if self.value == '+':
                return left_val + right_val
            
            if self.value == '-':
                return left_val - right_val
            
            if self.value == '*':
                return left_val * right_val
            
            if self.value == '/': 
                return np.divide(left_val, right_val, out=np.zeros_like(left_val), where=right_val!=0)
            
            if self.value == 'pow': 
                return np.power(np.abs(left_val), np.clip(right_val, -3, 3))
            
        if self.node_type == Node.u_op:

            if self.value == 'sin': 
                return np.sin(left_val)
            
            if self.value == 'cos': 
                return np.cos(left_val)
            
            if self.value == 'sqrt': 
                return np.sqrt(np.abs(left_val))
            
    def __str__(self):

        if self.node_type == Node.const or self.node_type == Node.var:
            return str(self.value)
        
        elif self.node_type == Node.u_op:
            return f"{self.value}({self.left})"
        
        elif self.node_type == Node.b_op:
            return f"({self.left} {self.value} {self.right})"
        

binary_ops = ['+', '-', '*', '/', 'pow'] 
unary_ops = ['sin', 'cos', 'sqrt'] 

def generate_random_tree(max_depth):
    
    if max_depth <= 1 or random.random() < 0.3:

        if random.random() < 0.5:
            return Node(Node.var, 'x')
        else:
            return Node(Node.const, round(random.uniform(-10, 10), 2))

    if random.random() < 0.7:
        op = random.choice(binary_ops)
        left = generate_random_tree(max_depth - 1)
        right = generate_random_tree(max_depth - 1)
        return Node(Node.b_op, op, left, right)
    else:
        op = random.choice(unary_ops)
        left = generate_random_tree(max_depth - 1)
        return Node(Node.u_op, op, left)

def initialize_population(pop_size, max_depth):

    #pop = []
    #for i in range(pop_size):
    #    pop.append(generate_random_tree(max_depth))
    return [generate_random_tree(max_depth) for _ in range(pop_size)]


def calculate_mse(tree, x_train, y_train):

    try:
        y_pred = tree.evaluate(x_train)
        mse = np.mean((y_pred - y_train)**2)

        if np.isnan(mse) or np.isinf(mse):
            return 1e10
        
        return mse
    
    except:
        return 1e10
    

def evaluate_pop(population, x_train, y_train):

    mse_score = []
    for p in population:
        score = calculate_mse(p, x_train, y_train)
        mse_score.append(score)
    return mse_score


def get_all_nodes(node):

    nodes = [node]
    if node.left:
        nodes.extend(get_all_nodes(node.left))
    if node.right:
        nodes.extend(get_all_nodes(node.right))

    return nodes


def get_depth(node):
    if node is None or node.node_type in [Node.const, Node.var]:
        return 1
    return 1 + max(get_depth(node.left) if node.left else 0, get_depth(node.right) if node.right else 0)

def subtree_crossover(parent1, parent2, max_depth=7):
    
    for _ in range(5): 
        child1 = copy.deepcopy(parent1)
        child2 = copy.deepcopy(parent2)
        nodes1, nodes2 = get_all_nodes(child1), get_all_nodes(child2)
        t1, t2 = random.choice(nodes1), random.choice(nodes2)
        
        t1.node_type, t2.node_type = t2.node_type, t1.node_type
        t1.value, t2.value = t2.value, t1.value
        t1.left, t2.left = t2.left, t1.left
        t1.right, t2.right = t2.right, t1.right
        
        if get_depth(child1) <= max_depth and get_depth(child2) <= max_depth:
            return child1, child2
    return copy.deepcopy(parent1), copy.deepcopy(parent2)


def subtree_mutation(tree, max_depth=3):

    mutated_tree = copy.deepcopy(tree)
    nodes = get_all_nodes(mutated_tree)
    target = random.choice(nodes)

    new_subtree = generate_random_tree(max_depth=2)

    target.node_type = new_subtree.node_type
    target.value = new_subtree.value
    target.left = new_subtree.left
    target.right = new_subtree.right

    return mutated_tree


def tournament_selection(population, scores, k=4):

    selected_pops = random.sample(range(len(population)), k)
    best_mse = selected_pops[0]
    for i in selected_pops:
        if scores[i] < scores[best_mse]:
            best_mse = i
    return population[best_mse]


def run_gp(x_train, y_train, pop_size=1000, generations=150, max_depth=4):

    population = initialize_population(pop_size, max_depth)

    best_overall_tree = None
    best_overall_mse = float('inf')

    for gen in range(generations):
        scores = evaluate_pop(population, x_train, y_train)
        min_score = min(scores)

        if min_score < best_overall_mse:
            best_overall_mse = min_score
            best_overall_tree = copy.deepcopy(population[scores.index(min_score)])

        new_pop = []
        new_pop.append(best_overall_tree)

        while len(new_pop) < pop_size:

            p1 = tournament_selection(population, scores)
            p2 = tournament_selection(population,scores)

            if random.random() < 0.8:
                c1, c2 = subtree_crossover(p1, p2)
            else:
                c1 = copy.deepcopy(p1)
                c2 = copy.deepcopy(p2)

            if random.random() < 0.2:
                c1 = subtree_mutation(c1)
            if random.random() < 0.2:
                c2 = subtree_mutation(c2)

            new_pop.extend([c1, c2])

        population = new_pop[:pop_size]

        if gen % 5 == 0:
            print(f"Generation {gen}: Best MSE = {best_overall_mse:.4f}")

    return best_overall_tree, best_overall_mse



#def plot_results(tree, x_train, y_train):

#    y_pred = tree.evaluate(x_train)
#    idx = np.argsort(x_train)
    
#    plt.figure(figsize=(10, 6))
#    plt.scatter(x_train[idx], y_train[idx], color='blue', label='Actual Data', alpha=0.3)
#    plt.plot(x_train[idx], y_pred[idx], color='red', label='GP Prediction', linewidth=2)
#    plt.title(f"Symbolic Regression Result\nFormula: {tree}")
#    plt.legend()
#    plt.show()

x_sym = sp.symbols('x')

def tree_to_sympy(node):
    if node.node_type == Node.const:
        return sp.Float(node.value)
    
    if node.node_type == Node.var:
        return x_sym
    
    if node.node_type == Node.u_op:
        arg = tree_to_sympy(node.left)
        if node.value == 'sin':
            return sp.sin(arg)
        if node.value == 'cos':
            return sp.cos(arg)
        if node.value == 'sqrt':
            return sp.sqrt(sp.Abs(arg))
    
    if node.node_type == Node.b_op:
        left = tree_to_sympy(node.left)
        right = tree_to_sympy(node.right)

        if node.value == '+':
            return left + right
        if node.value == '-':
            return left - right
        if node.value == '*':
            return left * right
        if node.value == '/':
            return left / right
        if node.value == 'pow':
            return left ** right

def plot_comparison(target_func, tree, x_train, y_train, low=-100, high=100):
    
    x_line = np.linspace(low, high, 500)
    y_true = target_func(x_line)
    y_pred = tree.evaluate(x_line)
    
    plt.figure(figsize=(12, 7))
    plt.scatter(x_train, y_train, color='gray', alpha=0.2, label='Training Data (Points)')
    plt.plot(x_line, y_true, color='blue', linewidth=3, label='Target Function (Original)')
    plt.plot(x_line, y_pred, color='red', linestyle='--', linewidth=2, label='GP Found Function')
    
    plt.title(f"Comparison: Target vs Genetic Programming\nFinal Formula: {tree}", fontsize=12)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig("comparison_result.png")
    plt.show()



x_train, y_train = generate_data_set(target_func)
#x_plot = np.linspace(min(x_train), max(x_train), 500)
#y_true_plot = target_func(x_plot)
best_tree, best_score = run_gp(x_train, y_train)
#y_gp_plot = best_tree.evaluate(x_plot)


def draw_graph(x_train, y_train, best_tree):
    
    low, high = -10, 10 
    x_plot = np.linspace(low, high, 500)
    y_true_plot = target_func(x_plot)
    y_gp_plot = best_tree.evaluate(x_plot)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ticks = np.arange(low, high + 1, 1) 

    ax1.plot(x_plot, y_true_plot, color='blue', linewidth=2, label='Target (0.2x + sin(3x))')
    ax1.set_title("Target Function")
    ax1.set_xticks(ticks)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    ax1.legend()


    ax2.plot(x_plot, y_gp_plot, color='red', linewidth=2, label='GP Prediction')
    ax2.set_title("GP Found Function")
    ax2.set_xticks(ticks)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.show()




print(f"Final Formula: {best_tree}")
#plot_results(best_tree, x_train, y_train)
expr = tree_to_sympy(best_tree)
simplified_expr = sp.simplify(expr)
print("GP Formula:", expr)
print("Simplified Formula:", simplified_expr)
#plot_comparison(target_func, best_tree, x_train, y_train)
draw_graph(x_train, y_train, best_tree)

